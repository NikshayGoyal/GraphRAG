"""Local evaluation safety: OS-level network denial before model import."""
import ctypes, errno, socket, sys, runpy
lib=ctypes.CDLL("libseccomp.so.2",use_errno=True)
lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint];lib.seccomp_rule_add.restype=ctypes.c_int
lib.seccomp_load.argtypes=[ctypes.c_void_p];lib.seccomp_load.restype=ctypes.c_int
lib.seccomp_release.argtypes=[ctypes.c_void_p]
ctx=lib.seccomp_init(0x7fff0000)
if not ctx: raise RuntimeError("Network filter unavailable")
for name in [b"socket",b"socketpair",b"connect",b"sendto",b"sendmsg",b"sendmmsg"]:
    call=lib.seccomp_syscall_resolve_name(name)
    if call<0 or lib.seccomp_rule_add(ctx,0x00050000|errno.EPERM,call,0):raise RuntimeError("Could not deny networking")
if lib.seccomp_load(ctx):raise RuntimeError("Could not enforce network denial")
lib.seccomp_release(ctx)
try: socket.socket(socket.AF_INET,socket.SOCK_STREAM)
except PermissionError: print("Verified OS-level socket denial.",flush=True)
else: raise RuntimeError("Network probe unexpectedly succeeded")
if len(sys.argv)>1:
    mod=sys.argv.pop(1);runpy.run_module(mod,run_name="__main__")
