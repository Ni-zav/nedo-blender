/* SPDX-License-Identifier: GPL-3.0-or-later */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdbool.h>
#include <limits.h>

#include "nedo_core.c"

/* Stable ABI buffer access keeps the wheel independent of NumPy's C ABI. */
typedef struct {
    Py_buffer view;
    void *data;
} KernelBuffer;

static bool read_buffer(KernelBuffer *buffer, PyObject *object, char format,
                        size_t count, bool writable, bool nullable, const char *name)
{
    if (object == Py_None && nullable) return true;

    int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;
    if (writable) flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(object, &buffer->view, flags) < 0) return false;

    Py_buffer *view = &buffer->view;
    const char *actual = view->format;
    if (*actual == '@' || *actual == '=') ++actual;
    size_t itemsize = format == 'B' ? 1 : format == 'q' ? 8 : 4;
    bool same_type = *actual && actual[1] == '\0' && (*actual == format ||
        (*actual == 'l' && (format == 'q' || format == 'i')));
    if (!same_type || (size_t)view->itemsize != itemsize ||
        (size_t)view->len / itemsize < count || (uintptr_t)view->buf % itemsize != 0) {
        PyErr_Format(PyExc_ValueError, "Invalid native buffer for %s", name);
        return false;
    }
    buffer->data = view->len ? view->buf : NULL;
    return true;
}

static void release_buffers(KernelBuffer *buffers, size_t count)
{
    for (size_t index = 0; index < count; ++index) {
        if (buffers[index].view.obj) PyBuffer_Release(&buffers[index].view);
    }
}

static bool valid_count(int value)
{
    if (value >= 0 && value <= INT_MAX / 16) return true;
    PyErr_SetString(PyExc_ValueError, "Invalid NeDO kernel dimension");
    return false;
}

static int32_t *copy_component_ids(PyObject *comp_obj, int n, int num_components)
{
    KernelBuffer comp_buf = {0};
    int32_t *comp_ids = NULL;
    if (!read_buffer(&comp_buf, comp_obj, 'i', (size_t)n, false, false, "component_ids")) {
        release_buffers(&comp_buf, 1);
        return NULL;
    }
    const size_t bytes = (size_t)n * sizeof(*comp_ids);
    comp_ids = PyMem_Malloc(bytes);
    if (!comp_ids) {
        release_buffers(&comp_buf, 1);
        PyErr_NoMemory();
        return NULL;
    }
    memcpy(comp_ids, comp_buf.data, bytes);
    release_buffers(&comp_buf, 1);
    for (int i = 0; i < n; ++i) {
        if (comp_ids[i] < 0 || comp_ids[i] >= num_components) {
            PyMem_Free(comp_ids);
            PyErr_SetString(PyExc_ValueError, "Invalid NeDO component id");
            return NULL;
        }
    }
    return comp_ids;
}

static PyObject *py_network_features(PyObject *self, PyObject *args)
{
    int n, num_components = 1;
    PyObject *arrays, *comp_obj = Py_None;
    if (!PyArg_ParseTuple(args, "iO!|iO:network_features", &n, &PyTuple_Type, &arrays,
                          &num_components, &comp_obj)) return NULL;
    if (n <= 0 || n > INT_MAX / 16 || num_components < 1 || num_components > INT_MAX / 16 ||
        PyTuple_Size(arrays) != 7)
        return PyErr_Format(PyExc_ValueError, "Invalid feature dimensions");
    if (num_components > 1 && comp_obj == Py_None)
        return PyErr_Format(PyExc_ValueError, "component_ids required when num_components > 1");
    KernelBuffer io[7] = {0};
    const size_t sizes[] = {
        3u * n, 3u * n, 3u * n, 3u * num_components, (size_t)n, 3u * n, 9u * n
    };
    int32_t *comp_ids = NULL;
    PyObject *result = NULL;
    for (int i = 0; i < 7; ++i) {
        if (!read_buffer(&io[i], PyTuple_GetItem(arrays, i), i == 4 ? 'B' : 'f',
                         sizes[i], i >= 5, false, "feature buffer")) goto done;
    }
    if (num_components > 1) {
        comp_ids = copy_component_ids(comp_obj, n, num_components);
        if (!comp_ids) goto done;
    }
    int status;
    Py_BEGIN_ALLOW_THREADS
    NEDO_LOCK(g_nn_lock);
    status = network_features_comp(
        n, num_components, comp_ids,
        io[0].data, io[1].data, io[2].data, io[3].data,
        io[4].data, io[5].data, io[6].data
    );
    NEDO_UNLOCK(g_nn_lock);
    Py_END_ALLOW_THREADS
    if (status != 0) {
        PyErr_SetString(PyExc_RuntimeError, "NeDO network feature extraction failed");
        goto done;
    }
    result = Py_NewRef(Py_None);
done:
    PyMem_Free(comp_ids);
    release_buffers(io, 7);
    return result;
}

static PyObject *py_backend_info(PyObject *self, PyObject *unused)
{
    return PyUnicode_FromString(nedo_backend_info());
}

static PyObject *py_vertex_grad(PyObject *self, PyObject *args)
{
    int N, num_colliders;
    float dt, body_radius, body_stiffness, friction, friction_eps;
    PyObject *x;
    PyObject *inertial;
    PyObject *current;
    PyObject *mass;
    PyObject *gravity_vec;
    PyObject *wind_force;
    PyObject *body_points;
    PyObject *body_disp;
    PyObject *body_normals;
    PyObject *out_grad;
    if (!PyArg_ParseTuple(args, "iOOOOfOOiOOOffffO:vertex_grad",
                          &N, &x, &inertial, &current, &mass,
                          &dt, &gravity_vec, &wind_force, &num_colliders, &body_points,
                          &body_disp, &body_normals, &body_radius, &body_stiffness, &friction,
                          &friction_eps, &out_grad)) return NULL;
    if (!valid_count(N)) return NULL;
    if (!valid_count(num_colliders)) return NULL;
    if ((size_t)3 * N * num_colliders > INT_MAX) {
        PyErr_SetString(PyExc_ValueError, "Invalid NeDO body contact count");
        return NULL;
    }

    KernelBuffer buffers[10] = {0};
    PyObject *result = NULL;
    if (!read_buffer(&buffers[0], x, 'f', 3u * N,
                     false, false, "x")) goto done;
    if (!read_buffer(&buffers[1], inertial, 'f', 3u * N,
                     false, false, "inertial")) goto done;
    if (!read_buffer(&buffers[2], current, 'f', 3u * N,
                     false, false, "current")) goto done;
    if (!read_buffer(&buffers[3], mass, 'f', N,
                     false, false, "mass")) goto done;
    if (!read_buffer(&buffers[4], gravity_vec, 'f', 3,
                     false, false, "gravity_vec")) goto done;
    if (!read_buffer(&buffers[5], wind_force, 'f', 3u * N,
                     false, true, "wind_force")) goto done;
    if (!read_buffer(&buffers[6], body_points, 'f', (size_t)3 * N * num_colliders,
                     false, num_colliders == 0, "body_points")) goto done;
    if (!read_buffer(&buffers[7], body_disp, 'f', (size_t)3 * N * num_colliders,
                     false, num_colliders == 0, "body_disp")) goto done;
    if (!read_buffer(&buffers[8], body_normals, 'f', (size_t)3 * N * num_colliders,
                     false, num_colliders == 0, "body_normals")) goto done;
    if (!read_buffer(&buffers[9], out_grad, 'f', 3u * N,
                     true, false, "out_grad")) goto done;

    Py_BEGIN_ALLOW_THREADS
    nedo_vertex_grad(
        N, buffers[0].data, buffers[1].data, buffers[2].data,
        buffers[3].data, dt, buffers[4].data, buffers[5].data,
        num_colliders, buffers[6].data, buffers[7].data, buffers[8].data,
        body_radius, body_stiffness, friction, friction_eps,
        buffers[9].data);
    Py_END_ALLOW_THREADS
    result = Py_NewRef(Py_None);

done:
    release_buffers(buffers, 10);
    return result;
}

static PyObject *py_cloth_elasticity_grad_ex(PyObject *self, PyObject *args)
{
    int num_verts, num_faces, num_hinges;
    float mu, bulk, slope;
    PyObject *x;
    PyObject *faces;
    PyObject *dm_inv;
    PyObject *area;
    PyObject *hinges;
    PyObject *bending_weight;
    PyObject *face_mu;
    PyObject *face_bulk;
    PyObject *face_slope;
    PyObject *rest_angle;
    PyObject *grad;
    if (!PyArg_ParseTuple(args, "iOiOOOiOOfffOOOOO:cloth_elasticity_grad_ex",
                          &num_verts, &x, &num_faces, &faces, &dm_inv,
                          &area, &num_hinges, &hinges, &bending_weight, &mu,
                          &bulk, &slope, &face_mu, &face_bulk, &face_slope,
                          &rest_angle, &grad)) return NULL;
    if (!valid_count(num_verts)) return NULL;
    if (!valid_count(num_faces)) return NULL;
    if (!valid_count(num_hinges)) return NULL;

    KernelBuffer buffers[11] = {0};
    PyObject *result = NULL;
    if (!read_buffer(&buffers[0], x, 'f', 3u * num_verts,
                     false, false, "x")) goto done;
    if (!read_buffer(&buffers[1], faces, 'i', 3u * num_faces,
                     false, false, "faces")) goto done;
    if (!read_buffer(&buffers[2], dm_inv, 'f', 4u * num_faces,
                     false, false, "dm_inv")) goto done;
    if (!read_buffer(&buffers[3], area, 'f', num_faces,
                     false, false, "area")) goto done;
    if (!read_buffer(&buffers[4], hinges, 'i', 4u * num_hinges,
                     false, false, "hinges")) goto done;
    if (!read_buffer(&buffers[5], bending_weight, 'f', num_hinges,
                     false, false, "bending_weight")) goto done;
    if (!read_buffer(&buffers[6], face_mu, 'f', num_faces,
                     false, true, "face_mu")) goto done;
    if (!read_buffer(&buffers[7], face_bulk, 'f', num_faces,
                     false, true, "face_bulk")) goto done;
    if (!read_buffer(&buffers[8], face_slope, 'f', num_faces,
                     false, true, "face_slope")) goto done;
    if (!read_buffer(&buffers[9], rest_angle, 'f', num_hinges,
                     false, true, "rest_angle")) goto done;
    if (!read_buffer(&buffers[10], grad, 'f', 3u * num_verts,
                     true, false, "grad")) goto done;

    Py_BEGIN_ALLOW_THREADS
    nedo_cloth_elasticity_grad_ex(
        num_verts, buffers[0].data, num_faces, buffers[1].data,
        buffers[2].data, buffers[3].data, num_hinges, buffers[4].data,
        buffers[5].data, mu, bulk, slope,
        buffers[6].data, buffers[7].data, buffers[8].data, buffers[9].data,
        buffers[10].data);
    Py_END_ALLOW_THREADS
    result = Py_NewRef(Py_None);

done:
    release_buffers(buffers, 11);
    return result;
}

static PyObject *py_tet_elasticity_grad_ex(PyObject *self, PyObject *args)
{
    int num_verts, num_tets;
    float mu, lam;
    PyObject *x;
    PyObject *tets;
    PyObject *dm_inv;
    PyObject *volume;
    PyObject *stiffness_scale;
    PyObject *tet_mu;
    PyObject *tet_lam;
    PyObject *grad;
    if (!PyArg_ParseTuple(args, "iOiOOOffOOOO:tet_elasticity_grad_ex",
                          &num_verts, &x, &num_tets, &tets, &dm_inv,
                          &volume, &mu, &lam, &stiffness_scale, &tet_mu,
                          &tet_lam, &grad)) return NULL;
    if (!valid_count(num_verts)) return NULL;
    if (!valid_count(num_tets)) return NULL;

    KernelBuffer buffers[8] = {0};
    PyObject *result = NULL;
    if (!read_buffer(&buffers[0], x, 'f', 3u * num_verts,
                     false, false, "x")) goto done;
    if (!read_buffer(&buffers[1], tets, 'i', 4u * num_tets,
                     false, false, "tets")) goto done;
    if (!read_buffer(&buffers[2], dm_inv, 'f', 9u * num_tets,
                     false, false, "dm_inv")) goto done;
    if (!read_buffer(&buffers[3], volume, 'f', num_tets,
                     false, false, "volume")) goto done;
    if (!read_buffer(&buffers[4], stiffness_scale, 'f', num_tets,
                     false, true, "stiffness_scale")) goto done;
    if (!read_buffer(&buffers[5], tet_mu, 'f', num_tets,
                     false, true, "tet_mu")) goto done;
    if (!read_buffer(&buffers[6], tet_lam, 'f', num_tets,
                     false, true, "tet_lam")) goto done;
    if (!read_buffer(&buffers[7], grad, 'f', 3u * num_verts,
                     true, false, "grad")) goto done;

    Py_BEGIN_ALLOW_THREADS
    nedo_tet_elasticity_grad_ex(
        num_verts, buffers[0].data, num_tets, buffers[1].data,
        buffers[2].data, buffers[3].data, mu, lam,
        buffers[4].data, buffers[5].data, buffers[6].data, buffers[7].data);
    Py_END_ALLOW_THREADS
    result = Py_NewRef(Py_None);

done:
    release_buffers(buffers, 8);
    return result;
}

static PyObject *detect_contacts_impl(
    int num_verts, PyObject *pos, int num_faces, PyObject *faces,
    int num_edges, PyObject *edges, int num_vt_filter, PyObject *vt_filter,
    int num_ee_filter, PyObject *ee_filter, float query_radius, int max_pairs,
    PyObject *out_vt_v, PyObject *out_vt_f, PyObject *out_ee_a, PyObject *out_ee_b,
    PyObject *out_counts, PyObject *out_bucket_ends,
    int deform_verts, int deform_faces, int deform_edges, int include_self)
{
    if (!valid_count(num_verts)) return NULL;
    if (!valid_count(num_faces)) return NULL;
    if (!valid_count(num_edges)) return NULL;
    if (!valid_count(num_vt_filter)) return NULL;
    if (!valid_count(num_ee_filter)) return NULL;
    if (!valid_count(max_pairs)) return NULL;
    if (deform_verts < 0 || deform_verts > num_verts ||
        deform_faces < 0 || deform_faces > num_faces ||
        deform_edges < 0 || deform_edges > num_edges) {
        PyErr_SetString(PyExc_ValueError, "Invalid NeDO surface contact split");
        return NULL;
    }

    KernelBuffer buffers[11] = {0};
    PyObject *result = NULL;
    if (!read_buffer(&buffers[0], pos, 'f', 3u * num_verts,
                     false, false, "pos")) goto done;
    if (!read_buffer(&buffers[1], faces, 'i', 3u * num_faces,
                     false, false, "faces")) goto done;
    if (!read_buffer(&buffers[2], edges, 'i', 2u * num_edges,
                     false, false, "edges")) goto done;
    if (!read_buffer(&buffers[3], vt_filter, 'q', num_vt_filter,
                     false, false, "vt_filter")) goto done;
    if (!read_buffer(&buffers[4], ee_filter, 'q', num_ee_filter,
                     false, false, "ee_filter")) goto done;
    if (!read_buffer(&buffers[5], out_vt_v, 'i', max_pairs,
                     true, false, "out_vt_v")) goto done;
    if (!read_buffer(&buffers[6], out_vt_f, 'i', max_pairs,
                     true, false, "out_vt_f")) goto done;
    if (!read_buffer(&buffers[7], out_ee_a, 'i', max_pairs,
                     true, false, "out_ee_a")) goto done;
    if (!read_buffer(&buffers[8], out_ee_b, 'i', max_pairs,
                     true, false, "out_ee_b")) goto done;
    if (!read_buffer(&buffers[9], out_counts, 'i', 4,
                     true, false, "out_counts")) goto done;
    if (!read_buffer(&buffers[10], out_bucket_ends, 'i', 32,
                     true, true, "out_bucket_ends")) goto done;

    Py_BEGIN_ALLOW_THREADS
    nedo_detect_surface_contacts_bucketed(
        num_verts, buffers[0].data, num_faces, buffers[1].data,
        num_edges, buffers[2].data, num_vt_filter, buffers[3].data,
        num_ee_filter, buffers[4].data, query_radius, max_pairs,
        buffers[5].data, buffers[6].data, buffers[7].data, buffers[8].data,
        buffers[9].data, buffers[10].data,
        deform_verts, deform_faces, deform_edges, include_self);
    Py_END_ALLOW_THREADS
    result = Py_NewRef(Py_None);

done:
    release_buffers(buffers, 11);
    return result;
}

static PyObject *py_detect_self_contacts(PyObject *self, PyObject *args)
{
    int num_verts, num_faces, num_edges, num_vt_filter, num_ee_filter, max_pairs;
    float query_radius;
    PyObject *pos, *faces, *edges, *vt_filter, *ee_filter;
    PyObject *out_vt_v, *out_vt_f, *out_ee_a, *out_ee_b, *out_counts;
    PyObject *out_bucket_ends = Py_None;
    if (!PyArg_ParseTuple(args, "iOiOiOiOiOfiOOOOO|O:detect_self_contacts",
                          &num_verts, &pos, &num_faces, &faces, &num_edges,
                          &edges, &num_vt_filter, &vt_filter, &num_ee_filter, &ee_filter,
                          &query_radius, &max_pairs, &out_vt_v, &out_vt_f, &out_ee_a,
                          &out_ee_b, &out_counts, &out_bucket_ends)) return NULL;
    return detect_contacts_impl(
        num_verts, pos, num_faces, faces, num_edges, edges,
        num_vt_filter, vt_filter, num_ee_filter, ee_filter,
        query_radius, max_pairs, out_vt_v, out_vt_f, out_ee_a, out_ee_b, out_counts,
        out_bucket_ends, num_verts, num_faces, num_edges, 1);
}

static PyObject *py_detect_surface_contacts(PyObject *self, PyObject *args)
{
    int num_verts, num_faces, num_edges, num_vt_filter, num_ee_filter, max_pairs;
    int deform_verts, deform_faces, deform_edges, include_self;
    float query_radius;
    PyObject *pos, *faces, *edges, *vt_filter, *ee_filter;
    PyObject *out_vt_v, *out_vt_f, *out_ee_a, *out_ee_b, *out_counts;
    PyObject *out_bucket_ends = Py_None;
    if (!PyArg_ParseTuple(args, "iOiOiOiOiOfiOOOOOiiii|O:detect_surface_contacts",
                          &num_verts, &pos, &num_faces, &faces, &num_edges,
                          &edges, &num_vt_filter, &vt_filter, &num_ee_filter, &ee_filter,
                          &query_radius, &max_pairs, &out_vt_v, &out_vt_f, &out_ee_a,
                          &out_ee_b, &out_counts, &deform_verts, &deform_faces,
                          &deform_edges, &include_self, &out_bucket_ends)) return NULL;
    return detect_contacts_impl(
        num_verts, pos, num_faces, faces, num_edges, edges,
        num_vt_filter, vt_filter, num_ee_filter, ee_filter,
        query_radius, max_pairs, out_vt_v, out_vt_f, out_ee_a, out_ee_b, out_counts,
        out_bucket_ends, deform_verts, deform_faces, deform_edges, include_self);
}

static PyObject *py_cloth_contact_grad(PyObject *self, PyObject *args)
{
    int num_verts, num_faces, num_edges, vt_count, ee_count;
    float radius, stiffness, friction, friction_eps, dt, edge_eps, bucket_radius = 0.0f;
    PyObject *x, *current, *faces, *edges;
    PyObject *vt_v, *vt_f, *ee_a, *ee_b, *grad;
    PyObject *reference = Py_None, *bucket_ends = Py_None;
    if (!PyArg_ParseTuple(args, "iiiOOOOiOOiOOffffffO|OOf:cloth_contact_grad",
                          &num_verts, &num_faces, &num_edges, &x, &current,
                          &faces, &edges, &vt_count, &vt_v, &vt_f,
                          &ee_count, &ee_a, &ee_b, &radius, &stiffness,
                          &friction, &friction_eps, &dt, &edge_eps, &grad,
                          &reference, &bucket_ends, &bucket_radius)) return NULL;
    if (!valid_count(num_verts)) return NULL;
    if (!valid_count(num_faces)) return NULL;
    if (!valid_count(num_edges)) return NULL;
    if (!valid_count(vt_count)) return NULL;
    if (!valid_count(ee_count)) return NULL;

    KernelBuffer buffers[11] = {0};
    PyObject *result = NULL;
    if (!read_buffer(&buffers[0], x, 'f', 3u * num_verts,
                     false, false, "x")) goto done;
    if (!read_buffer(&buffers[1], current, 'f', 3u * num_verts,
                     false, false, "current")) goto done;
    if (!read_buffer(&buffers[2], faces, 'i', 3u * num_faces,
                     false, false, "faces")) goto done;
    if (!read_buffer(&buffers[3], edges, 'i', 2u * num_edges,
                     false, false, "edges")) goto done;
    if (!read_buffer(&buffers[4], vt_v, 'i', vt_count,
                     false, false, "vt_v")) goto done;
    if (!read_buffer(&buffers[5], vt_f, 'i', vt_count,
                     false, false, "vt_f")) goto done;
    if (!read_buffer(&buffers[6], ee_a, 'i', ee_count,
                     false, false, "ee_a")) goto done;
    if (!read_buffer(&buffers[7], ee_b, 'i', ee_count,
                     false, false, "ee_b")) goto done;
    if (!read_buffer(&buffers[8], grad, 'f', 3u * num_verts,
                     true, false, "grad")) goto done;
    if (!read_buffer(&buffers[9], reference, 'f', 3u * num_verts,
                     false, true, "reference")) goto done;
    if (!read_buffer(&buffers[10], bucket_ends, 'i', 32,
                     false, true, "bucket_ends")) goto done;

    Py_BEGIN_ALLOW_THREADS
    nedo_cloth_contact_grad_bucketed(
        num_verts, num_faces, num_edges, buffers[0].data,
        buffers[1].data, buffers[2].data, buffers[3].data, vt_count,
        buffers[4].data, buffers[5].data, ee_count, buffers[6].data,
        buffers[7].data, radius, stiffness, friction,
        friction_eps, dt, edge_eps,
        buffers[9].data, buffers[10].data, bucket_radius,
        buffers[8].data);
    Py_END_ALLOW_THREADS
    result = Py_NewRef(Py_None);

done:
    release_buffers(buffers, 11);
    return result;
}

static PyObject *py_dat_project(PyObject *self, PyObject *args)
{
    int N, num_faces, num_edges, vt_count, ee_count;
    float query_radius, gamma, bucket_radius = 0.0f;
    PyObject *reference, *proposed, *current, *faces, *edges;
    PyObject *vt_v, *vt_f, *ee_a, *ee_b, *out_positions;
    PyObject *bucket_ends = Py_None;
    if (!PyArg_ParseTuple(args, "iiiOOOOOiOOiOOffO|Of:dat_project",
                          &N, &num_faces, &num_edges, &reference, &proposed,
                          &current, &faces, &edges, &vt_count, &vt_v,
                          &vt_f, &ee_count, &ee_a, &ee_b, &query_radius,
                          &gamma, &out_positions, &bucket_ends, &bucket_radius)) return NULL;
    if (!valid_count(N)) return NULL;
    if (!valid_count(num_faces)) return NULL;
    if (!valid_count(num_edges)) return NULL;
    if (!valid_count(vt_count)) return NULL;
    if (!valid_count(ee_count)) return NULL;

    KernelBuffer buffers[11] = {0};
    PyObject *result = NULL;
    if (!read_buffer(&buffers[0], reference, 'f', 3u * N,
                     false, false, "reference")) goto done;
    if (!read_buffer(&buffers[1], proposed, 'f', 3u * N,
                     false, false, "proposed")) goto done;
    if (!read_buffer(&buffers[2], current, 'f', 3u * N,
                     false, false, "current")) goto done;
    if (!read_buffer(&buffers[3], faces, 'i', 3u * num_faces,
                     false, false, "faces")) goto done;
    if (!read_buffer(&buffers[4], edges, 'i', 2u * num_edges,
                     false, false, "edges")) goto done;
    if (!read_buffer(&buffers[5], vt_v, 'i', vt_count,
                     false, false, "vt_v")) goto done;
    if (!read_buffer(&buffers[6], vt_f, 'i', vt_count,
                     false, false, "vt_f")) goto done;
    if (!read_buffer(&buffers[7], ee_a, 'i', ee_count,
                     false, false, "ee_a")) goto done;
    if (!read_buffer(&buffers[8], ee_b, 'i', ee_count,
                     false, false, "ee_b")) goto done;
    if (!read_buffer(&buffers[9], out_positions, 'f', 3u * N,
                     true, false, "out_positions")) goto done;
    if (!read_buffer(&buffers[10], bucket_ends, 'i', 32,
                     false, true, "bucket_ends")) goto done;

    int status;
    Py_BEGIN_ALLOW_THREADS
    status = nedo_dat_project_bucketed(
        N, num_faces, num_edges, buffers[0].data,
        buffers[1].data, buffers[2].data, buffers[3].data, buffers[4].data,
        vt_count, buffers[5].data, buffers[6].data, ee_count,
        buffers[7].data, buffers[8].data, query_radius, gamma,
        buffers[10].data, bucket_radius,
        buffers[9].data);
    Py_END_ALLOW_THREADS
    result = PyLong_FromLong(status);

done:
    release_buffers(buffers, 11);
    return result;
}

static void destroy_collider_bvh_capsule(PyObject *capsule)
{
    NedoColliderBvh *bvh = (NedoColliderBvh *)PyCapsule_GetPointer(capsule, "nedo.collider_bvh");
    if (bvh) nedo_collider_bvh_destroy(bvh);
}

static PyObject *py_collider_bvh_create(PyObject *self, PyObject *args)
{
    int num_verts, num_tris;
    PyObject *verts_obj, *tris_obj;
    if (!PyArg_ParseTuple(args, "iOiO:collider_bvh_create",
                          &num_verts, &verts_obj, &num_tris, &tris_obj)) return NULL;
    if (!valid_count(num_verts) || !valid_count(num_tris)) return NULL;

    KernelBuffer buffers[2] = {0};
    PyObject *result = NULL;
    float *verts_copy = NULL;
    int32_t *tris_copy = NULL;
    if (!read_buffer(&buffers[0], verts_obj, 'f', 3u * num_verts, false, num_verts == 0, "verts")) goto done;
    if (!read_buffer(&buffers[1], tris_obj, 'i', 3u * num_tris, false, num_tris == 0, "tris")) goto done;

    if (num_verts > 0 && num_tris > 0) {
        size_t vb = (size_t)num_verts * 3u * sizeof(float);
        size_t tb = (size_t)num_tris * 3u * sizeof(int32_t);
        verts_copy = PyMem_Malloc(vb);
        tris_copy = PyMem_Malloc(tb);
        if (!verts_copy || !tris_copy) {
            PyErr_NoMemory();
            goto done;
        }
        memcpy(verts_copy, buffers[0].data, vb);
        memcpy(tris_copy, buffers[1].data, tb);
    }

    NedoColliderBvh *bvh = NULL;
    Py_BEGIN_ALLOW_THREADS
    bvh = nedo_collider_bvh_create(num_verts, verts_copy, num_tris, tris_copy);
    Py_END_ALLOW_THREADS
    if (!bvh) {
        PyErr_NoMemory();
        goto done;
    }
    result = PyCapsule_New(bvh, "nedo.collider_bvh", destroy_collider_bvh_capsule);
    if (!result) nedo_collider_bvh_destroy(bvh);

done:
    PyMem_Free(verts_copy);
    PyMem_Free(tris_copy);
    release_buffers(buffers, 2);
    return result;
}

static PyObject *py_collider_bvh_refit(PyObject *self, PyObject *args)
{
    PyObject *capsule, *verts_obj;
    if (!PyArg_ParseTuple(args, "OO:collider_bvh_refit", &capsule, &verts_obj)) return NULL;
    NedoColliderBvh *bvh = (NedoColliderBvh *)PyCapsule_GetPointer(capsule, "nedo.collider_bvh");
    if (!bvh) return NULL;
    KernelBuffer vbuf = {0};
    PyObject *result = NULL;
    float *verts_copy = NULL;
    if (!read_buffer(&vbuf, verts_obj, 'f', 3u * (size_t)bvh->num_verts,
                     false, bvh->num_verts == 0, "verts")) goto done;
    if (bvh->num_verts > 0) {
        size_t vb = (size_t)bvh->num_verts * 3u * sizeof(float);
        verts_copy = PyMem_Malloc(vb);
        if (!verts_copy) {
            PyErr_NoMemory();
            goto done;
        }
        memcpy(verts_copy, vbuf.data, vb);
    }
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = nedo_collider_bvh_refit(bvh, verts_copy);
    Py_END_ALLOW_THREADS
    if (status != 0) {
        PyErr_SetString(PyExc_RuntimeError, "NeDO collider BVH refit failed");
        goto done;
    }
    result = Py_NewRef(Py_None);
done:
    PyMem_Free(verts_copy);
    release_buffers(&vbuf, 1);
    return result;
}

static PyObject *py_collider_bvh_query(PyObject *self, PyObject *args)
{
    PyObject *capsule, *qpts_obj, *out_pts_obj, *out_nrm_obj, *out_faces_obj, *out_dist_obj;
    int num_queries;
    float reach;
    if (!PyArg_ParseTuple(args, "OiOfOOOO:collider_bvh_query",
                          &capsule, &num_queries, &qpts_obj, &reach,
                          &out_pts_obj, &out_nrm_obj, &out_faces_obj, &out_dist_obj)) return NULL;
    if (!valid_count(num_queries)) return NULL;
    NedoColliderBvh *bvh = (NedoColliderBvh *)PyCapsule_GetPointer(capsule, "nedo.collider_bvh");
    if (!bvh) return NULL;
    KernelBuffer buffers[5] = {0};
    PyObject *result = NULL;
    if (!read_buffer(&buffers[0], qpts_obj, 'f', 3u * num_queries, false, num_queries == 0, "query_pts")) goto done;
    if (!read_buffer(&buffers[1], out_pts_obj, 'f', 3u * num_queries, true, num_queries == 0, "out_pts")) goto done;
    if (!read_buffer(&buffers[2], out_nrm_obj, 'f', 3u * num_queries, true, num_queries == 0, "out_nrm")) goto done;
    if (!read_buffer(&buffers[3], out_faces_obj, 'i', num_queries, true, num_queries == 0, "out_faces")) goto done;
    if (!read_buffer(&buffers[4], out_dist_obj, 'f', num_queries, true, num_queries == 0, "out_dist")) goto done;

    Py_BEGIN_ALLOW_THREADS
    nedo_collider_bvh_query(
        bvh, num_queries, buffers[0].data, reach,
        buffers[1].data, buffers[2].data, buffers[3].data, buffers[4].data);
    Py_END_ALLOW_THREADS
    result = Py_NewRef(Py_None);
done:
    release_buffers(buffers, 5);
    return result;
}

/* The checkpoint loader enforces the same depth and width limits. */
#define MAX_NETWORK_DEPTH 8
#define NETWORK_ARRAY_COUNT 24
#define BLOCK_ARRAY_COUNT 10
#define NETWORK_IO_COUNT 10

static PyObject *py_network_forward(PyObject *self, PyObject *args)
{
    int n, width, depth, num_components = 1;
    PyObject *weights, *inputs, *comp_obj = Py_None;
    if (!PyArg_ParseTuple(args, "iiiO!O!|iO:network_forward", &n, &width, &depth,
                         &PyTuple_Type, &weights, &PyTuple_Type, &inputs,
                         &num_components, &comp_obj)) return NULL;
    if (!valid_count(n) || !valid_count(num_components)) return NULL;
    if (n == 0 || num_components < 1 || width < 1 || width > 512 || depth < 1 || depth > MAX_NETWORK_DEPTH ||
        PyTuple_Size(weights) != NETWORK_ARRAY_COUNT || PyTuple_Size(inputs) != NETWORK_IO_COUNT) {
        PyErr_SetString(PyExc_ValueError, "Invalid NeDO network dimensions or argument count");
        return NULL;
    }
    if (num_components > 1 && comp_obj == Py_None) {
        PyErr_SetString(PyExc_ValueError, "component_ids required when num_components > 1");
        return NULL;
    }

    size_t w = (size_t)width;
    const size_t weight_sizes[] = {
        9 * w, w, w * w, w,                         /* encoder */
        w, w, w * w, w, w, w, 4 * w * w, 4 * w, 4 * w * w, w, /* per-block arrays */
        w, w,                                  /* output norm */
        w * w, w, 3 * w, 3, w * w, w, 3 * w, 3         /* direction and scale heads */
    };
    const size_t io_sizes[] = {
        3u * n, 3u * n, 3u * n, 3u * num_components, (size_t)n, 0, n + 1u,
        3u * n, 3u * n, 3u * num_components
    };
    const char io_formats[] = {'f', 'f', 'f', 'f', 'B', 'i', 'i', 'f', 'f', 'f'};
    KernelBuffer io[NETWORK_IO_COUNT] = {0};
    KernelBuffer weight_buffers[NETWORK_ARRAY_COUNT - BLOCK_ARRAY_COUNT +
                                BLOCK_ARRAY_COUNT * MAX_NETWORK_DEPTH] = {0};
    const float *parameters[NETWORK_ARRAY_COUNT] = {0};
    const float *blocks[BLOCK_ARRAY_COUNT][MAX_NETWORK_DEPTH];
    PyObject *result = NULL;
    int32_t *row_ptr = NULL;
    int32_t *comp_ids = NULL;
    size_t buffer_index = 0;
    for (int index = 0; index < NETWORK_IO_COUNT; ++index) {
        if (!read_buffer(&io[index], PyTuple_GetItem(inputs, index), io_formats[index],
                         io_sizes[index], index >= 7, false, "network input/output")) goto done;
    }
    if (num_components > 1) {
        comp_ids = copy_component_ids(comp_obj, n, num_components);
        if (!comp_ids) goto done;
    }
    for (int index = 0; index < NETWORK_ARRAY_COUNT; ++index) {
        PyObject *weight = PyTuple_GetItem(weights, index);
        if (index >= 4 && index < 4 + BLOCK_ARRAY_COUNT) {
            if (!PyTuple_Check(weight) || PyTuple_Size(weight) != depth) {
                PyErr_SetString(PyExc_ValueError, "Invalid NeDO network block count");
                goto done;
            }
            for (int block = 0; block < depth; ++block) {
                KernelBuffer *buffer = &weight_buffers[buffer_index++];
                if (!read_buffer(buffer, PyTuple_GetItem(weight, block), 'f',
                                 weight_sizes[index], false, false, "block weight")) goto done;
                blocks[index - 4][block] = buffer->data;
            }
        } else {
            KernelBuffer *buffer = &weight_buffers[buffer_index++];
            if (!read_buffer(buffer, weight, 'f', weight_sizes[index],
                             false, false, "network weight")) goto done;
            parameters[index] = buffer->data;
        }
    }

    /* Use the validated offsets even if the caller edits its buffer
       while the native kernel runs without the GIL. */
    const size_t row_bytes = (n + 1u) * sizeof(*row_ptr);
    row_ptr = PyMem_Malloc(row_bytes);
    if (!row_ptr) {
        PyErr_NoMemory();
        goto done;
    }
    memcpy(row_ptr, io[6].data, row_bytes);
    if (row_ptr[n] < 0 || (size_t)row_ptr[n] > (size_t)io[5].view.len / sizeof(int32_t)) {
        PyErr_SetString(PyExc_ValueError, "Invalid NeDO network neighbor count");
        goto done;
    }
    if (row_ptr[0] != 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid NeDO network row offsets");
        goto done;
    }
    for (int i = 0; i < n; ++i) {
        if (row_ptr[i] > row_ptr[i + 1]) {
            PyErr_SetString(PyExc_ValueError, "Invalid NeDO network row offsets");
            goto done;
        }
    }

    int status;
    Py_BEGIN_ALLOW_THREADS
    status = nedo_network_forward_comp(
        n, width, depth, io[0].data, io[1].data, io[2].data, io[3].data,
        io[4].data, io[5].data, row_ptr,
        parameters[0], parameters[1], parameters[2], parameters[3],
        blocks[0], blocks[1], blocks[2], blocks[3], blocks[4],
        blocks[5], blocks[6], blocks[7], blocks[8], blocks[9],
        parameters[14], parameters[15], parameters[16], parameters[17], parameters[18],
        parameters[19], parameters[20], parameters[21], parameters[22], parameters[23],
        io[7].data, io[8].data, io[9].data,
        num_components, comp_ids);
    Py_END_ALLOW_THREADS
    result = PyLong_FromLong(status);

done:
    PyMem_Free(comp_ids);
    PyMem_Free(row_ptr);
    release_buffers(weight_buffers, buffer_index);
    release_buffers(io, NETWORK_IO_COUNT);
    return result;
}

#ifdef __OBJC__
static PyObject *metal_create(PyObject *, PyObject *);
static PyObject *metal_forward(PyObject *, PyObject *);
#endif

static PyMethodDef methods[] = {
#ifdef __OBJC__
    {"metal_create", metal_create, METH_VARARGS, NULL},
    {"metal_forward", metal_forward, METH_VARARGS, NULL},
#endif
    {"nedo_backend_info", py_backend_info, METH_NOARGS, NULL},
    {"nedo_vertex_grad", py_vertex_grad, METH_VARARGS, NULL},
    {"nedo_cloth_elasticity_grad_ex", py_cloth_elasticity_grad_ex, METH_VARARGS, NULL},
    {"nedo_tet_elasticity_grad_ex", py_tet_elasticity_grad_ex, METH_VARARGS, NULL},
    {"nedo_detect_self_contacts", py_detect_self_contacts, METH_VARARGS, NULL},
    {"nedo_detect_surface_contacts", py_detect_surface_contacts, METH_VARARGS, NULL},
    {"nedo_cloth_contact_grad", py_cloth_contact_grad, METH_VARARGS, NULL},
    {"nedo_dat_project", py_dat_project, METH_VARARGS, NULL},
    {"collider_bvh_create", py_collider_bvh_create, METH_VARARGS, NULL},
    {"collider_bvh_refit", py_collider_bvh_refit, METH_VARARGS, NULL},
    {"collider_bvh_query", py_collider_bvh_query, METH_VARARGS, NULL},
    {"network_features", py_network_features, METH_VARARGS, NULL},
    {"network_forward", py_network_forward, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_nedo_blender_native",
    "Native kernels for NeDO Neural Physics.",
    0,
    methods
};

PyMODINIT_FUNC PyInit__nedo_blender_native(void)
{
    PyObject *m = PyModule_Create(&module);
    if (!m) return NULL;
    if (PyModule_AddIntConstant(m, "SUPPORTS_COMPONENT_SCALING", 1) < 0 ||
        PyModule_AddIntConstant(m, "SUPPORTS_BUCKETED_CONTACTS", 1) < 0 ||
        PyModule_AddIntConstant(m, "SUPPORTS_COLLIDER_BVH", 1) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
