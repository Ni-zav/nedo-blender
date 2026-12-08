# Security Policy

## Supported Versions

| Version | Supported | Security Notes |
|---|---|---|
| `1.3.x` | Yes | Runtime `.pt` unpickling disabled; `.npz` (`allow_pickle=False`) + SHA-256 verified; C99 bounds-checked |
| `1.0.0` – `1.2.0` | **No (Upgrade Recommended)** | Contained an unrestricted `builtins` allowlist in custom `.pt` checkpoint loading (CVE-class unsafe deserialization if loading untrusted `.pt` files) and unchecked C99 vertex indices |

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on https://github.com/Ni-zav/nedo-blender/security/advisories (or open an issue without exploit payloads requesting a private contact).

## Security Architecture

1. **Non-Executable Checkpoint Loading**:
   - Inside Blender (`nedo_sim/core/weights.py`), only `.npz` files loaded with `allow_pickle=False` are accepted.
   - Direct PyTorch `.pt` loading is disabled in Blender. Offline conversion (`scripts/convert_weights.py`) uses a strict fail-closed pickle allowlist (`collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, and float storage classes only — zero `builtins`), strict zip/tensor size caps, and explicit bounds checking (no unchecked `as_strided`).
   - Bundled weights (`nedo_sim/weights/nedo_2026_12_05.npz`) are verified on load against SHA-256 `6665e3b9d8669491e8de8759cb71a579cd96b47b0b83cbb63806e889453727c1`.
2. **Expected Filesystem & Network Behavior**:
   - **Network**: None. The add-on never makes network requests.
   - **Filesystem**: Reads only the bundled or user-selected `.npz` weight file and optionally loads the compiled `libnedo_core_<arch>.{dylib,so,dll}` from inside the add-on's own `core/native/` directory.
   - **Subprocesses**: Never runs automatically on install/register. Only invokes the local C compiler (`clang`/`cc`) if the user explicitly clicks **Compile Native Accelerator**.
3. **Native Binary Provenance & Release Integrity**:
   - Every release ZIP includes `SHA256SUMS.txt` and `MANIFEST_INVENTORY.txt`.
   - Users can verify the ZIP before installing:
     ```bash
     shasum -a 256 -c SHA256SUMS.txt
     ```
   - Users who prefer pure Python without any prebuilt binary can delete `nedo_sim/core/native/libnedo_core_*.dylib` (or select `Pure NumPy` in Advanced); the add-on falls back to NumPy automatically.
