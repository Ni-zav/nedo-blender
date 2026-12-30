// SPDX-License-Identifier: GPL-3.0-or-later
// Compile the stable ABI wrapper as Objective-C on macOS only.
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "module.c"

// The bundled network has 96 channels. One SIMD group handles a vertex
// during normalization, with three adjacent groups of 32 channels.
#define MSL(...) @#__VA_ARGS__
static NSString *source = @"#include <metal_stdlib>\n" MSL(
using namespace metal;
kernel void activate(device float *x, device const float *bias, constant uint &mode,
                     uint i [[thread_position_in_grid]]) {
    float v = x[i] + bias[i % (mode == 2 ? 384 : 96)];
    if (mode == 1) v /= 1 + exp(clamp(-v, -40.0f, 40.0f));
    if (mode == 2) v *= 0.5f * (1 + tanh(0.79788456f * (v + 0.044715f*v*v*v)));
    x[i] = v;
}
kernel void normalizeRow(device const float *x, device const float *w, device const float *b,
                         device float *y, uint i [[thread_position_in_grid]]) {
    uint k = i % 32, j = i / 32 * 96 + k;
    float3 v(x[j], x[j+32], x[j+64]);
    v -= simd_sum(v.x + v.y + v.z) / 96.0f;
    v *= rsqrt(simd_sum(dot(v,v)) / 96.0f + 1e-5f);
    for (uint c=0; c<3; ++c) y[j+32*c] = v[c]*w[k+32*c]+b[k+32*c];
}
kernel void gatherMean(device const float *x, device const uint *neighbors,
                       device const uint *rows, device float *y, uint i [[thread_position_in_grid]]) {
    uint begin = rows[i/96], end = rows[i/96+1];
    float s = 0;
    for (uint p=begin; p<end; ++p) s += x[neighbors[p]*96+i%96];
    y[i] = s / float(end-begin);
}
kernel void direction(device const float *x, device const float *w, device const float *bias,
                      device float *y, uint i [[thread_position_in_grid]]) {
    uint k = i%32, j = i/32*96+k;
    float3 v(x[j], x[j+32], x[j+64]);
    for (uint c=0; c<3; ++c) {
        float3 f(w[k*3+c],w[k*3+c+96],w[k*3+c+192]);
        float s = simd_sum(dot(v,f));
        if (!k) y[i/32*3+c] = tanh(s+bias[c]);
    }
}
kernel void poolRows(device const float *x, device float *out, constant uint &n,
                     uint i [[thread_position_in_grid]]) {
    uint row = i/96*128;
    float sum = 0;
    for (uint j=row; j<min(n,row+128); ++j) sum += x[j*96+i%96];
    out[i] = sum;
}
kernel void poolOrder(device const float *x, device const uint *order,
                      device const uint *starts, device const uint *ends,
                      device float *out, uint i [[thread_position_in_grid]]) {
    uint chunk = i/96, ch = i%96;
    float sum = 0;
    for (uint p=starts[chunk]; p<ends[chunk]; ++p) sum += x[order[p]*96+ch];
    out[i] = sum;
}
);

@interface NedoMetal : NSObject {
@public
    int n;
    int num_chunks;
    BOOL use_order;
    id<MTLCommandQueue> queue;
    NSDictionary *pipelines;
    NSArray<id<MTLBuffer>> *params;
    id<MTLBuffer> input, hidden, norm, scratch, expanded, output, pooled;
    id<MTLBuffer> pool_order, pool_starts, pool_ends;
    NSMutableDictionary *products;
}
@end
@implementation NedoMetal
@end

static void destroy_metal(PyObject *capsule) {
    CFRelease(PyCapsule_GetPointer(capsule, "nedo.metal"));
}

static PyObject *make_context(int n, KernelBuffer *buffers, int num_chunks, const KernelBuffer *order_bufs) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device || !MPSSupportsMTLDevice(device))
        return PyErr_Format(PyExc_RuntimeError, "No Metal Performance Shaders device");
    NedoMetal *ctx = [NedoMetal new];
    ctx->n = n;
    ctx->use_order = (order_bufs != NULL);
    ctx->num_chunks = order_bufs ? num_chunks : (n + 127) / 128;
    ctx->queue = [device newCommandQueue];
    ctx->products = [NSMutableDictionary new];
    NSError *error = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    // Fast transcendental math produced NaNs on high-magnitude inputs.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    }
    else
#endif
        options.fastMathEnabled = NO;
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:&error];
    if (!lib) return PyErr_Format(PyExc_RuntimeError, "%s", error.localizedDescription.UTF8String);
    NSMutableDictionary *kernels = [NSMutableDictionary new];
    for (NSString *name in @[@"activate", @"normalizeRow", @"gatherMean", @"direction", @"poolRows", @"poolOrder"]) {
        id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:
            [lib newFunctionWithName:name] error:&error];
        if (!ps || ps.threadExecutionWidth != 32)
            return PyErr_Format(PyExc_RuntimeError, "Unsupported Metal kernel %s", name.UTF8String);
        kernels[name] = ps;
    }
    ctx->pipelines = kernels;
    NSMutableArray *params = [NSMutableArray new];
    for (int i=0; i<22; ++i) {
        id<MTLBuffer> p = [device newBufferWithBytes:buffers[i].data length:buffers[i].view.len
                                           options:MTLResourceStorageModeShared];
        if (!p) return PyErr_NoMemory();
        [params addObject:p];
    }
    ctx->params = params;
    if (order_bufs) {
        ctx->pool_order = [device newBufferWithBytes:order_bufs[0].data length:(size_t)n*sizeof(int32_t)
                                             options:MTLResourceStorageModeShared];
        ctx->pool_starts = [device newBufferWithBytes:order_bufs[1].data length:(size_t)num_chunks*sizeof(int32_t)
                                              options:MTLResourceStorageModeShared];
        ctx->pool_ends = [device newBufferWithBytes:order_bufs[2].data length:(size_t)num_chunks*sizeof(int32_t)
                                            options:MTLResourceStorageModeShared];
        if (!ctx->pool_order || !ctx->pool_starts || !ctx->pool_ends) return PyErr_NoMemory();
    }
    size_t rows = (size_t)n * sizeof(float);
    ctx->input = [device newBufferWithLength:rows*9 options:MTLResourceStorageModeShared];
    ctx->output = [device newBufferWithLength:rows*3 options:MTLResourceStorageModeShared];
    ctx->pooled = [device newBufferWithLength:(size_t)ctx->num_chunks*96ul*4 options:MTLResourceStorageModeShared];
    ctx->hidden = [device newBufferWithLength:rows*96 options:MTLResourceStorageModePrivate];
    ctx->norm = [device newBufferWithLength:rows*96 options:MTLResourceStorageModePrivate];
    ctx->scratch = [device newBufferWithLength:rows*96 options:MTLResourceStorageModePrivate];
    ctx->expanded = [device newBufferWithLength:rows*384 options:MTLResourceStorageModePrivate];
    if (!ctx->queue || !ctx->input || !ctx->output || !ctx->pooled || !ctx->hidden ||
        !ctx->norm || !ctx->scratch || !ctx->expanded) return PyErr_NoMemory();
    PyObject *result = PyCapsule_New((__bridge_retained void *)ctx, "nedo.metal", destroy_metal);
    if (!result) CFRelease((__bridge CFTypeRef)ctx);
    return result;
}

static PyObject *metal_create(PyObject *self, PyObject *args) {
    int n;
    PyObject *arrays;
    PyObject *order_obj = Py_None, *starts_obj = Py_None, *ends_obj = Py_None;
    if (!PyArg_ParseTuple(args, "iO!|OOO:metal_create", &n, &PyTuple_Type, &arrays,
                          &order_obj, &starts_obj, &ends_obj)) return NULL;
    if (n < 1 || n > 1000000 || PyTuple_Size(arrays) != 22)
        return PyErr_Format(PyExc_ValueError, "Invalid Metal network dimensions");
    bool has_order = (order_obj != Py_None || starts_obj != Py_None || ends_obj != Py_None);
    if (has_order && (order_obj == Py_None || starts_obj == Py_None || ends_obj == Py_None))
        return PyErr_Format(PyExc_ValueError, "Invalid Metal component pooling arguments");
    const int w=96;
    const int sizes[] = {9*w,w,w*w,w, w,w,w*w,w,w,w,4*w*w,4*w,4*w*w,w,
                         w,w,w*w,w,3*w,3,n,n+1};
    KernelBuffer buffers[22] = {0};
    KernelBuffer order_bufs[3] = {0};
    PyObject *result = NULL;
    int num_chunks = 0;
    for (int i=0; i<22; ++i)
        if (!read_buffer(&buffers[i], PyTuple_GetItem(arrays,i), i<20?'f':'i',
                         sizes[i], false, false, "Metal parameters")) goto done;
    const int32_t *rows=buffers[21].data, *neighbors=buffers[20].data;
    if (rows[0] || rows[n] < n || rows[n] > buffers[20].view.len/4) goto invalid;
    for (int i=0; i<n; ++i) if (rows[i]>=rows[i+1]) goto invalid;
    for (int i=0; i<rows[n]; ++i) if ((unsigned)neighbors[i]>=(unsigned)n) goto invalid;
    if (has_order) {
        if (!read_buffer(&order_bufs[0], order_obj, 'i', (size_t)n, false, false, "Metal pool order") ||
            !read_buffer(&order_bufs[1], starts_obj, 'i', 1, false, false, "Metal pool starts") ||
            !read_buffer(&order_bufs[2], ends_obj, 'i', 1, false, false, "Metal pool ends")) goto done;
        size_t len_s = (size_t)order_bufs[1].view.len / sizeof(int32_t);
        size_t len_e = (size_t)order_bufs[2].view.len / sizeof(int32_t);
        if (len_s == 0 || len_s != len_e || len_s > (size_t)n) goto invalid;
        num_chunks = (int)len_s;
        const int32_t *ord = order_bufs[0].data;
        const int32_t *st = order_bufs[1].data;
        const int32_t *en = order_bufs[2].data;
        for (int i=0; i<n; ++i) if ((unsigned)ord[i] >= (unsigned)n) goto invalid;
        for (int k=0; k<num_chunks; ++k) if (st[k] < 0 || en[k] < st[k] || en[k] > n) goto invalid;
    }
    @autoreleasepool {
        @try { result = make_context(n, buffers, num_chunks, has_order ? order_bufs : NULL); }
        @catch (NSException *exc) { PyErr_SetString(PyExc_RuntimeError, exc.reason.UTF8String); }
    }
    goto done;
invalid:
    PyErr_SetString(PyExc_ValueError, "Invalid Metal adjacency");
done:
    release_buffers(order_bufs, 3);
    release_buffers(buffers, 22);
    return result;
}

static MPSMatrix *matrix(id<MTLBuffer> buffer, int rows, int columns) {
    MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
        columns:columns rowBytes:columns*4 dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:desc];
}

static NSString *encode_network(NedoMetal *ctx, KernelBuffer *io) {
    int n = ctx->n;
    NSArray *p = ctx->params;
    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    memcpy(ctx->input.contents, io[0].data, n*9ul*4);
    void (^kernel)(NSString *, int, NSArray *, int) = ^(NSString *name, int count, NSArray *args, int value) {
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        [encoder setComputePipelineState:ctx->pipelines[name]];
        for (NSUInteger i=0; i<args.count; ++i) [encoder setBuffer:args[i] offset:0 atIndex:i];
        if (value>=0) [encoder setBytes:&value length:4 atIndex:args.count];
        [encoder dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [encoder endEncoding];
    };
    void (^linear)(id<MTLBuffer>, int, int, int, id<MTLBuffer>, int, BOOL) =
    ^(id<MTLBuffer> x, int k, int index, int width, id<MTLBuffer> y, int mode, BOOL residual) {
        MPSMatrixMultiplication *op = ctx->products[@(index)];
        if (!op) {
            op = [[MPSMatrixMultiplication alloc] initWithDevice:ctx->queue.device
                transposeLeft:NO transposeRight:NO resultRows:n resultColumns:width
                interiorColumns:k alpha:1 beta:residual?1:0];
            ctx->products[@(index)] = op;
        }
        [op encodeToCommandBuffer:cmd leftMatrix:matrix(x,n,k) rightMatrix:matrix(p[index],k,width)
                     resultMatrix:matrix(y,n,width)];
        kernel(@"activate", n*width, @[y,p[index+1]], mode);
    };
    linear(ctx->input,9,0,96,ctx->scratch,1,NO);
    linear(ctx->scratch,96,2,96,ctx->hidden,0,NO);
    kernel(@"normalizeRow", n*32, @[ctx->hidden,p[4],p[5],ctx->norm], -1);
    kernel(@"gatherMean", n*96, @[ctx->norm,p[20],p[21],ctx->scratch], -1);
    linear(ctx->scratch,96,6,96,ctx->hidden,0,YES);
    kernel(@"normalizeRow", n*32, @[ctx->hidden,p[8],p[9],ctx->norm], -1);
    linear(ctx->norm,96,10,384,ctx->expanded,2,NO);
    linear(ctx->expanded,384,12,96,ctx->hidden,0,YES);
    kernel(@"normalizeRow", n*32, @[ctx->hidden,p[14],p[15],ctx->norm], -1);
    if (ctx->use_order) {
        kernel(@"poolOrder", ctx->num_chunks*96,
               @[ctx->norm, ctx->pool_order, ctx->pool_starts, ctx->pool_ends, ctx->pooled], -1);
    } else {
        kernel(@"poolRows", ((n+127)/128)*96, @[ctx->norm,ctx->pooled], n);
    }
    linear(ctx->norm,96,16,96,ctx->scratch,1,NO);
    kernel(@"direction", n*32, @[ctx->scratch,p[18],p[19],ctx->output], -1);
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
        return cmd.error.localizedDescription ?: @"Metal command failed";
    memcpy(io[1].data, ctx->output.contents, n*3ul*4);
    memcpy(io[2].data, ctx->pooled.contents, ctx->pooled.length);
    return nil;
}

static PyObject *metal_forward(PyObject *self, PyObject *args) {
    PyObject *capsule, *x, *out, *pool;
    if (!PyArg_ParseTuple(args,"OOOO",&capsule,&x,&out,&pool)) return NULL;
    NedoMetal *ctx = (__bridge NedoMetal *)PyCapsule_GetPointer(capsule, "nedo.metal");
    if (!ctx) return NULL;
    KernelBuffer io[3] = {0};
    int n = ctx->n;
    if (read_buffer(io,x,'f',(size_t)n*9,false,false,"features") &&
        read_buffer(io+1,out,'f',(size_t)n*3,true,false,"direction") &&
        read_buffer(io+2,pool,'f',(size_t)ctx->num_chunks*96,true,false,"pool")) {
        @autoreleasepool {
            NSString *failure = nil;
            Py_BEGIN_ALLOW_THREADS
            @try { @synchronized (ctx) { failure = encode_network(ctx, io); } }
            @catch (NSException *exc) { failure = exc.reason; }
            Py_END_ALLOW_THREADS
            if (failure) PyErr_SetString(PyExc_RuntimeError, failure.UTF8String);
        }
    }
    release_buffers(io,3);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
