"""Compiles the C code the first time it is used, and loads it with ctypes.

The compiler is `gcc` unless the variable TEMPERED_DAG_CC names another one. The libraries are
kept in a `build` folder next to the sources and rebuilt when a source changes."""
import ctypes
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

CSRC = Path(__file__).resolve().parent / 'csrc'


def array(dtype):
    """ctypes argument: a contiguous array of `dtype`."""
    return np.ctypeslib.ndpointer(dtype, flags='C_CONTIGUOUS')


def build(source, openmp=True):
    """Path of the shared library of `source`, compiled if needed."""
    source = Path(source)
    library = source.parent / 'build' / f'lib{source.stem}.so'
    newest = max(p.stat().st_mtime for p in [source, *source.parent.glob('*.h')])
    if not library.exists() or library.stat().st_mtime < newest:
        library.parent.mkdir(exist_ok=True)
        temporary = library.with_suffix(f'.{os.getpid()}.tmp')   # several processes at once
        command = [os.environ.get('TEMPERED_DAG_CC', 'gcc'), '-O3', '-shared', '-fPIC']
        command += (['-fopenmp'] if openmp else []) + ['-o', str(temporary), str(source), '-lm']
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as error:
            raise RuntimeError('A C compiler is needed (gcc, or the one in TEMPERED_DAG_CC)') from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f'{" ".join(command)} failed:\n{error.stderr}') from error
        temporary.replace(library)
    return library


@lru_cache(maxsize=None)
def sampler():
    """Parent-set lists, Gibbs sampling and AIS (`csrc/sampler.c`)."""
    lib = ctypes.CDLL(str(build(CSRC / 'sampler.c')))
    c_int, c_int64, c_double, handle = ctypes.c_int, ctypes.c_int64, ctypes.c_double, ctypes.c_void_p
    i32, i64, u32, u64, f64 = map(array, (np.int32, np.int64, np.uint32, np.uint64, np.float64))
    lib.tds_lists_from_data.restype = handle
    lib.tds_lists_from_data.argtypes = [i32, c_int, c_int, i32, c_double, c_int, c_double, c_int,
                                        u64, i64, i64]
    lib.tds_lists_given.restype = handle
    lib.tds_lists_given.argtypes = [c_int, c_int, i64, u64, f64, i64, i64]
    lib.tds_free.restype = None
    lib.tds_free.argtypes = [handle]
    lib.tds_get_list.restype = None
    lib.tds_get_list.argtypes = [handle, c_int, u64, f64]
    lib.tds_membership.argtypes = [handle, f64]
    lib.tds_gibbs.argtypes = [
        handle, c_int, c_int, c_int64, c_int, i64, c_int64, c_int, f64, c_double, c_int, i64, i32,
        c_int, ctypes.POINTER(c_int64), u64, i32, u32, i64, f64, f64, f64, f64, f64, c_int64, i64,
        i64, f64, i64]
    lib.tds_ais.argtypes = [handle, c_int, c_int, c_int, f64, c_int64, c_int64, u64, i32, u32, f64,
                            f64, f64]
    return lib


@lru_cache(maxsize=None)
def kernel():
    """Climbing to a local maximum and the kernel towards a class (`csrc/kernel.c`)."""
    lib = ctypes.CDLL(str(build(CSRC / 'kernel.c', openmp=False)))
    i32, i64, u64, f64 = map(array, (np.int32, np.int64, np.uint64, np.float64))
    lib.tdk_model.restype = ctypes.c_void_p
    lib.tdk_model.argtypes = [ctypes.c_int, i64, u64, f64, ctypes.c_int]
    lib.tdk_free.restype = None
    lib.tdk_free.argtypes = [ctypes.c_void_p]
    lib.tdk_class_kernel.argtypes = [ctypes.c_void_p, ctypes.c_int64, u64, ctypes.c_int, i32, i32,
                                     i64, i32, u64, ctypes.c_double, f64]
    lib.tdk_climb.argtypes = [ctypes.c_void_p, u64, ctypes.c_int]
    return lib


def generator_states(seeds):
    """State of `np.random.default_rng(seed)` for each seed, as the C code reads it."""
    words, has_uint32, uinteger = [], [], []
    for seed in seeds:
        state = np.random.default_rng(seed).bit_generator.state
        for number in (state['state']['state'], state['state']['inc']):
            words += [number >> 64, number & (2 ** 64 - 1)]
        has_uint32.append(state['has_uint32'])
        uinteger.append(state['uinteger'])
    return (np.array(words, dtype=np.uint64), np.array(has_uint32, dtype=np.int32),
            np.array(uinteger, dtype=np.uint32))
