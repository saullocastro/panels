r"""Build of the Cython extensions of panels

The package metadata, including the version, is in ``pyproject.toml``.
This file keeps only what ``pyproject.toml`` cannot express: the Cython
extensions with their compiler flags per platform and the file
``panels/version.py``, written from the version of ``pyproject.toml``
and read by ``panels.version`` and by the configuration of the documentation.
"""
import copy
import platform
import os
import re
import shlex
import subprocess
import sys
import sysconfig

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
from Cython.Build import cythonize

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


setupdir = os.path.dirname(os.path.abspath(__file__))


def read_version():
    with open(os.path.join(setupdir, 'pyproject.toml'), 'rb') as f:
        return tomllib.load(f)['project']['version']


# NOTE the year of the copyright of the documentation, read by its
#      configuration
YEAR = '2026'


def write_version_py(version):
    """Write ``panels/version.py``, with the fields ``short_version``,
    ``version``, ``full_version``, ``svn_revision``, ``isreleased``,
    ``__year__`` and ``__version__``, all from the version
    of ``pyproject.toml``"""
    cnt = """# This file is generated automatically by the setup.py
short_version = '%(version)s'
version = '%(version)s'
full_version = '%(version)s'
svn_revision = ''
isreleased = %(isreleased)s
__year__ = '%(year)s'
__version__ = version
"""
    # NOTE a final release has only numbers, e.g. 0.14.0, a development or
    #      pre-release version has a suffix, e.g. 0.15.0.dev0 or 0.15.0rc1
    isreleased = re.fullmatch(r'\d+(\.\d+)*', version) is not None
    version_file = os.path.join(setupdir, 'panels', 'version.py')
    with open(version_file, 'w', encoding='utf-8', newline='\n') as f:
        f.write(cnt % {'version': version,
                       'isreleased': str(isreleased),
                       'year': YEAR,
                       })


write_version_py(read_version())

# NOTE a coverage build, see .github/workflows/coverage.yml, requested with
#      CYTHON_TRACE_NOGIL in the environment or with --define CYTHON_TRACE...
trace = ('CYTHON_TRACE_NOGIL' in os.environ.keys()
         or any('CYTHON_TRACE' in arg for arg in sys.argv))

# NOTE flags for speed. OpenMP stays, since panels/models/clpt_field.pyx uses
#      prange. GCC and Clang get -O3 explicitly, because the level inherited
#      from the Python build is not guaranteed, and -fno-math-errno, which
#      lets sqrt() compile to a single instruction and changes no result.
#      MSVC is already at its fastest standard-conforming setting with the
#      /O2 and /GL that setuptools passes, except for the modules of
#      MSVC_SSA_OFF below. Flags that change floating-point
#      results, such as /fp:fast or -ffast-math, and flags that tie a wheel to
#      the CPU that built it, such as -march=native, are deliberately left out
# NOTE a WebAssembly build for Pyodide, see .github/workflows/pyodide.yml,
#      cross-compiled with Emscripten by pyodide-build, which sets PYODIDE=1;
#      platform.system() would return the system of the build machine
emscripten = (os.environ.get('PYODIDE') == '1'
              or sys.platform == 'emscripten'
              or sysconfig.get_platform().startswith('emscripten'))
# NOTE never a coverage build for WebAssembly: the line tracing would only
#      slow down the wheel and the tests in Pyodide
trace = trace and not emscripten



def static_runtime_flags():
    r"""GCC link flags of the static runtime libraries that the compiler finds

    The wheels link libgcc and libstdc++ statically, such that they do not
    depend on the runtime of the build machine. A compiler without the static
    archive, e.g. the system GCC 4.8.5 of CentOS 7 without
    libstdc++-static, prints the bare name for ``-print-file-name``, and the
    flag is then left out with a message. PANELS_STATIC_RUNTIME=0 leaves both
    flags out, PANELS_STATIC_RUNTIME=1 keeps both without the check.
    """
    flags = {'libgcc.a': '-static-libgcc', 'libstdc++.a': '-static-libstdc++'}
    env = os.environ.get('PANELS_STATIC_RUNTIME')
    if env == '0':
        return []
    if env == '1':
        return list(flags.values())
    cxx = os.environ.get('CXX') or sysconfig.get_config_var('CXX') or 'g++'
    out = []
    for lib, flag in flags.items():
        try:
            path = subprocess.run(shlex.split(cxx)[:1] + ['-print-file-name=%s' % lib],
                                  capture_output=True, text=True).stdout.strip()
        except OSError:
            path = ''
        if os.path.isabs(path) and os.path.exists(path):
            out.append(flag)
        else:
            print('panels setup.py: %s not found by %s, %s left out'
                  % (lib, cxx, flag))
    return out


define_macros = []
if emscripten:
    # NOTE Emscripten has no OpenMP, prange then runs serially, every OpenMP
    #      call generated by Cython being guarded by #ifdef _OPENMP. emcc is
    #      Clang based; the GCC runtime link flags do not apply
    compile_args = ['-O3', '-fno-math-errno']
    link_args = []
elif platform.system() == 'Windows':
    compile_args = ['/O2', '/openmp']
    link_args = []
elif platform.system() == 'Linux':
    compile_args = ['-O3', '-fno-math-errno', '-fopenmp']
    link_args = ['-fopenmp'] + static_runtime_flags()
else: # MAC-OS
    compile_args = ['-O3', '-fno-math-errno']
    link_args = []

if trace:
    # NOTE the flags of the normal build, without OpenMP, such that the
    #      tracing happens in the main thread. Every traced line is a call to
    #      __Pyx_TraceLine() with its line number, which the compiler keeps,
    #      such that the coverage is the same as unoptimized (/Od gave the
    #      same report, 30 % slower). Since Python 3.12 Cython traces through
    #      sys.monitoring by default, which the Cython.Coverage plugin cannot
    #      follow, hence the legacy tracing
    compile_args = [arg for arg in compile_args if 'openmp' not in arg]
    link_args = []
    define_macros = [('CYTHON_TRACE_NOGIL', '1'),
                     ('CYTHON_USE_SYS_MONITORING', '0')]

include_dirs = [
    r'./panels/core/include',
            ]

extensions = [
# Bardell functions
    Extension('panels.bardell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/bardell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
# field calculation
    Extension('panels.models.clpt_field',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/clpt_field.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
# shell models
    Extension('panels.models.plate_clpt_donnell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/plate_clpt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_clpt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_clpt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_clpt_gl',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/plate_clpt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_clpt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_clpt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_clpt_donnell',
        sources=[
            './panels/models/annular_clpt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_clpt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_clpt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_clpt_gl',
        sources=[
            './panels/models/annular_clpt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_clpt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_clpt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_clpt_tl',
        sources=[
            './panels/models/annular_clpt_tl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_clpt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_clpt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_fsdt_donnell',
        sources=[
            './panels/models/annular_fsdt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_fsdt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_fsdt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_fsdt_gl',
        sources=[
            './panels/models/annular_fsdt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_fsdt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_fsdt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_fsdt_tl',
        sources=[
            './panels/models/annular_fsdt_tl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_fsdt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_fsdt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_tsdt_donnell',
        sources=[
            './panels/models/annular_tsdt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_tsdt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_tsdt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_tsdt_gl',
        sources=[
            './panels/models/annular_tsdt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_tsdt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_tsdt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_tsdt_tl',
        sources=[
            './panels/models/annular_tsdt_tl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.annular_tsdt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/annular_tsdt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_clpt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_clpt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.fsdt_tsdt_field',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/fsdt_tsdt_field.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_fsdt_donnell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/plate_fsdt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_fsdt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_fsdt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_tsdt_donnell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/plate_tsdt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_tsdt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_tsdt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_fsdt_donnell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_fsdt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_fsdt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_fsdt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_fsdt_sanders',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_fsdt_sanders.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_fsdt_sanders_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_fsdt_sanders_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_tsdt_donnell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_tsdt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_tsdt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_tsdt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_tsdt_sanders',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_tsdt_sanders.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_tsdt_sanders_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_tsdt_sanders_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_fsdt_gl',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/plate_fsdt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_fsdt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_fsdt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_fsdt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_fsdt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_fsdt_gl',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_fsdt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_fsdt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_fsdt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_tsdt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_tsdt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_tsdt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_tsdt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_fsdt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_fsdt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_tsdt_gl',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/plate_tsdt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.plate_tsdt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/plate_tsdt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_tsdt_gl',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_tsdt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_tsdt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_tsdt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_clpt_donnell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_clpt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_clpt_donnell_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_clpt_donnell_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_clpt_sanders',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_clpt_sanders.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_clpt_sanders_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_clpt_sanders_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_clpt_gl',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/models/cylshell_clpt_gl.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_clpt_gl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_clpt_gl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.models.cylshell_clpt_tl_num',
        sources=[
            './panels/core/src/bardell_functions.cpp',
            './panels/models/cylshell_clpt_tl_num.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
# stiffener models
    Extension('panels.stiffener.models.bladestiff1d_clt_donnell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/stiffener/models/bladestiff1d_clt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.stiffener.models.bladestiff2d_clt_donnell',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/stiffener/models/bladestiff2d_clt_donnell.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.stiffener.models.bladestiff2d_clt_sanders',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/stiffener/models/bladestiff2d_clt_sanders.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.stiffener.models.bladestiff2d_clt_face',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/stiffener/models/bladestiff2d_clt_face.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),

# multi-domain connections
    Extension('panels.multidomain.connections.kCBFxcte',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/multidomain/connections/kCBFxcte.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.multidomain.connections.kCBFycte',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/multidomain/connections/kCBFycte.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.multidomain.connections.kCBFxycte',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/multidomain/connections/kCBFxycte.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.multidomain.connections.kCSSxcte',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/multidomain/connections/kCSSxcte.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.multidomain.connections.kCSSycte',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/multidomain/connections/kCSSycte.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
# multi-domain connections
    Extension('panels.multidomain.connections.kCpd',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/multidomain/connections/kCpd.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),
    Extension('panels.multidomain.connections.kCSB_dmg',
        sources=[
            './panels/core/src/bardell.cpp',
            './panels/core/src/bardell_functions.cpp',
            './panels/multidomain/connections/kCSB_dmg.pyx',
            ],
        include_dirs=include_dirs, extra_compile_args=compile_args,
              extra_link_args=link_args, define_macros=define_macros,
              language='c++'),

    ]

# NOTE MSVC only: the SSA optimizer of MSVC is off (/d2SSAOptimizer-) for the
#      modules of MSVC_SSA_OFF. Their generated integrand functions are very
#      large, and MSVC optimizes each function on a single thread; with /O2
#      and /GL the code generation of annular_tsdt_tl_num, at the link
#      (/LTCG), takes more than 45 min of CPU time (2.6 h of wall time in a
#      full build), and that of annular_clpt_tl_num 15 min. Whole-program
#      optimization is not the cause: with /GL- the same code generation
#      moves to the compiler and takes as long. With the SSA optimizer off,
#      and /O2 and /GL kept, each of them builds in under 1 min, and the
#      assembly of their matrices and vectors runs as fast as with the
#      default flags (differences within +-10 %, of either sign, the
#      scatter of the measurement). GCC and Clang compile each file at -O3
#      with no link-time step, in normal time, and get no change
MSVC_SSA_OFF = [
    'panels.models.annular_clpt_tl_num',
    'panels.models.annular_tsdt_tl_num',
    ]
if platform.system() == 'Windows' and not emscripten:
    for ext in extensions:
        if ext.name in MSVC_SSA_OFF:
            ext.extra_compile_args = (ext.extra_compile_args
                                      + ['/d2SSAOptimizer-'])

def generated_with_other_trace_mode(ext):
    r"""Whether the C++ file generated from a Cython source of ``ext`` was
    generated with, or without, line tracing, the opposite of this build

    cythonize regenerates a C++ file only when its source is newer, so
    switching between a coverage build and a normal one would otherwise
    reuse the C++ file of the other mode without notice.
    """
    for source in ext.sources:
        if not source.endswith('.pyx'):
            continue
        cpp = os.path.splitext(source)[0] + '.cpp'
        if os.path.isfile(cpp):
            with open(cpp, encoding='utf-8', errors='ignore') as f:
                if ('__Pyx_TraceLine(' in f.read()) != trace:
                    return True
    return False

# NOTE line tracing only for a coverage build, since the profiling hooks it
#      generates otherwise stay active in every function call
ext_modules = cythonize(extensions,
                        compiler_directives={'linetrace': trace},
                        language_level=3,
                        force=any(generated_with_other_trace_mode(ext)
                                  for ext in extensions),
                        )

class build_ext_separate_temp(build_ext):
    r"""``build_ext`` with a temporary directory per extension

    The shared C++ sources, e.g. ``panels/core/src/bardell.cpp``, are
    compiled by every extension that lists them, to the same object file
    in the common temporary directory. With a parallel build, ``build_ext
    -j N``, two extensions then wrote the same object file at once, which
    failed on Windows with MSVC; each extension now compiles into its own
    directory, the same compilations as before.
    """
    def build_extension(self, ext):
        cmd = copy.copy(self)
        cmd.build_temp = os.path.join(self.build_temp, ext.name)
        return build_ext.build_extension(cmd, ext)


setup(
    ext_modules=ext_modules,
    cmdclass={'build_ext': build_ext_separate_temp},
)
