# Symbolically calculates the penalty stiffness matrices of the connection of
# the flange of the blade stiffener with a 2D flange
# (panels.stiffener.BladeStiff2D) to the face of the base, or of the skin
# without base, on the side of the flange, and writes the kernels to
# panels/stiffener/models/bladestiff2d_clt_face.pyx
#
# Run:  python bladestiff2d_clt_face.py
#
# The flange (a plate, plate_clpt_donnell, width bf, its own approximation
# functions r along x and s along the width) lies on the side of negative z
# of the skin, its edge eta_f = -1 at the root, with the local axes of the
# flange rotated by 90 degrees about x (u = uf, v = wf, w = -vf, see
# ../bladestiff2d_clt_sanders). The skin and the base share the
# approximation functions (f along x, g along y) and the Ritz constants of
# the bay. The connection with the option face='lower' of BladeStiff2D ties
# the edge of the flange to the points of the face z = zf of the base (or of
# the skin), zf < 0 measured from the middle surface of the skin, with the
# Kirchhoff-Love kinematics of the skin
#
#     u(zf) = u - zf w,x
#     v(zf) = (1 + zf rinv) v - zf w,y
#     w(zf) = w
#     -phiy = w,y - rinv v          (rotation of the normal about x, sign of
#                                    w_f,y of the flange)
#
# rinv being the factor 1/r of the Sanders-Koiter term z v/r, as in the
# connection 'BFycte' at a face of MultiDomain
# (panels/multidomain/connections/kCBFycte_face.py,
# ../../multidomain_penalization/bfycte_face.py): rinv = 1/r on a curved bay
# with the Sanders-Koiter kinematics at the face, rinv = 0 on a flat bay or
# with the Donnell kinematics of the model. The penalty energy is
#
#     U = 1/2 int_0^a [kt (u(zf) - uf)^2 + kt (v(zf) - wf)^2 + kt (w + vf)^2
#                      + kr (w,y - rinv v - wf,y)^2] dx
#
# which gives the blocks kCss (skin) and kCsf (coupling, assembled in full,
# the block kCfs = kCsf^T is not written); the block of the flange kCff is
# that of the kernels fkCff of ../bladestiff2d_clt_donnell and
# ../bladestiff2d_clt_sanders (check_kCff_unchanged). Kernels written:
#
#     kCss: fkCss_face,  kCsf: fkCsf_face
#
# Checks:
#
# - check_reference_surface: zf = 0 gives the kCss and kCsf of
#   ../bladestiff2d_clt_sanders (rinv = 1/r) and of the Donnell kernels
#   (rinv = 0);
# - check_rigid_motions: the six rigid motions of the cylinder (rinv = 1/r)
#   and of the flat bay (rinv = 0) give zero residuals of the four connected
#   quantities, the flange moving rigidly with its root at the face; with
#   rinv = 0 on a cylinder (Donnell kinematics of the model) the rotation
#   about the axis leaves the residuals -zf alpha of v(zf) = wf and alpha
#   of the rotation, as 'BFycte' with kinematics='model'
#
# In the kernels the functions g of the skin and s of the flange are
# evaluated at eta(ys) and eta_f = -1, and only f and r are integrated along
# x, in closed form with the integrals of Bardell's functions integral_ff,
# integral_ffp and integral_fpfp
import os
import re

import numpy as np
from sympy import (Matrix as M, var, expand, Poly, simplify, Symbol, sin,
                   cos, diff)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
PYX = os.path.join(REPO, 'panels', 'stiffener', 'models',
                   'bladestiff2d_clt_face.pyx')

var('a, b, r, bf, kt, kr, zf, rinv')

FIELDS = ('u', 'v', 'w')


def vectors(f, g, AB):
    r"""Shape functions of the term ``AB`` ('A' or 'B') of a domain with
    approximation functions named ``f`` along x and ``g`` along y"""
    s = lambda fname, gname: (var('%s%s%s' % (f, AB, fname))
                              *var('%s%s%s' % (g, AB, gname)))
    return dict(
        u=M([[s('u', 'u'), 0, 0]]),
        v=M([[0, s('v', 'v'), 0]]),
        w=M([[0, 0, s('w', 'w')]]),
        w_xi=M([[0, 0, s('w_xi', 'w')]]),
        w_eta=M([[0, 0, s('w', 'w_eta')]]),
        )


sA, sB = vectors('f', 'g', 'A'), vectors('f', 'g', 'B')
sAf, sBf = vectors('r', 's', 'A'), vectors('r', 's', 'B')


def face(s, zf=zf, rinv=rinv):
    r"""Rows of ``u(zf), v(zf), w`` and of the rotation ``w,y - rinv v`` of
    the skin"""
    uz = s['u'] - zf*(2/a)*s['w_xi']
    vz = (1 + zf*rinv)*s['v'] - zf*(2/b)*s['w_eta']
    rot = (2/b)*s['w_eta'] - rinv*s['v']
    return uz, vz, s['w'], rot


def blocks(zf=zf, rinv=rinv):
    uA, vA, wA, rotA = face(sA, zf, rinv)
    uB, vB, wB, rotB = face(sB, zf, rinv)
    rotBf = (2/bf)*sBf['w_eta']
    rotAf = (2/bf)*sAf['w_eta']
    kCss = (a/2)*(kt*uA.T*uB + kt*vA.T*vB + kt*wA.T*wB + kr*rotA.T*rotB)
    kCsf = (a/2)*(-kt*uA.T*sBf['u'] - kt*vA.T*sBf['w'] + kt*wA.T*sBf['v']
                  - kr*rotA.T*rotBf)
    kCff = (a/2)*(kt*sAf['u'].T*sBf['u'] + kt*sAf['v'].T*sBf['v']
                  + kt*sAf['w'].T*sBf['w'] + kr*rotAf.T*rotBf)
    return kCss, kCsf, kCff


kCss, kCsf, kCff = blocks()


def check_reference_surface():
    r"""``zf = 0`` gives the blocks of the connection at the middle surface:
    those of ``bladestiff2d_clt_sanders`` with ``rinv = 1/r`` and those of
    ``bladestiff2d_clt_donnell`` with ``rinv = 0``"""
    import importlib.util
    path = os.path.join(HERE, '..', 'bladestiff2d_clt_sanders',
                        'bladestiff2d_clt_sanders.py')
    spec = importlib.util.spec_from_file_location('sanders', path)
    sanders = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sanders)
    for mine, theirs in zip(blocks(0, 1/r), (sanders.kCss, sanders.kCsf,
                                              sanders.kCff)):
        d = expand(mine - theirs)
        assert d == M.zeros(*d.shape)
    # Donnell: the rotation w,y of ../bladestiff2d_clt_donnell
    rA, rB = (2/b)*sA['w_eta'], (2/b)*sB['w_eta']
    rBf = (2/bf)*sBf['w_eta']
    kCss_d = (a/2)*(kt*sA['u'].T*sB['u'] + kt*sA['v'].T*sB['v']
                    + kt*sA['w'].T*sB['w'] + kr*rA.T*rB)
    kCsf_d = (a/2)*(-kt*sA['u'].T*sBf['u'] - kt*sA['v'].T*sBf['w']
                    + kt*sA['w'].T*sBf['v'] - kr*rA.T*rBf)
    for mine, theirs in zip(blocks(0, 0), (kCss_d, kCsf_d)):
        d = expand(mine - theirs)
        assert d == M.zeros(*d.shape)
    print('check_reference_surface: passed')


def check_kCff_unchanged():
    r"""The block of the flange does not depend on ``zf`` and ``rinv``"""
    assert not kCff.has(zf) and not kCff.has(rinv)
    print('check_kCff_unchanged: passed')


def check_rigid_motions():
    r"""Residuals of the connected quantities under the rigid motions

    Cylinder of radius ``r``, ``y = r theta`` the arc length, ``z`` along the
    outward normal: the displacements of the middle surface and of the flange
    under the translations ``(tx, ty, tz)`` along the Cartesian axes ``X``
    (the axis), ``Y``, ``Z`` and the rotations ``(ox, oy, oz)`` about them.
    The flange lies in the plane through the axis at ``theta``, along the
    inward normal, the point ``yf`` of its width at the radius ``r + zf -
    yf``, its axes ``x``, ``yf`` (``-z`` of the skin) and its normal ``zf``
    (``y`` of the skin). The flat bay is the limit with ``z`` along ``Z``.

    """
    th, x, yf, z = var('theta, x, yf, z')
    tx, ty, tz, ox, oy, oz = var('tx, ty, tz, ox, oy, oz')
    alpha = Symbol('alpha')

    def rigid(X, Y, Z):
        t = M([tx, ty, tz])
        o = M([ox, oy, oz])
        return t + o.cross(M([X, Y, Z]))

    # cylinder: position of a point at z along the normal
    er = M([0, cos(th), sin(th)])
    et = M([0, -sin(th), cos(th)])
    ex = M([1, 0, 0])
    P = lambda z: ex*x + er*(r + z)
    dsk = rigid(*P(0))
    u, v, w = ex.dot(dsk), et.dot(dsk), er.dot(dsk)
    # derivatives along x and y = r theta
    w_x, w_y = diff(w, x), diff(w, th)/r
    # displacement of the flange at its point yf, in its axes
    dfl = rigid(*P(zf - yf))
    uf, vf, wf = ex.dot(dfl), -er.dot(dfl), et.dot(dfl)
    wf_y = diff(wf, yf)
    res = [u - zf*w_x - uf.subs(yf, 0),
           (1 + zf/r)*v - zf*w_y - wf.subs(yf, 0),
           w + vf.subs(yf, 0),
           (w_y - v/r) - wf_y]
    assert all(simplify(ri) == 0 for ri in res)
    # Donnell kinematics of the model (rinv = 0) on the cylinder: rotation
    # about the axis, ox = alpha, the other motions being zero
    sub = {tx: 0, ty: 0, tz: 0, ox: alpha, oy: 0, oz: 0}
    resd = [simplify((v - zf*w_y - wf.subs(yf, 0)).subs(sub)),
            simplify((w_y - wf_y).subs(sub))]
    assert resd == [-zf*alpha, alpha]
    # flat bay: y along Y, z along Z, the flange along -Z
    y = var('y')
    dsk = rigid(x, y, 0)
    u, v, w = dsk[0], dsk[1], dsk[2]
    dfl = rigid(x, y, zf - yf)
    uf, vf, wf = dfl[0], -dfl[2], dfl[1]
    res = [u - zf*diff(w, x) - uf.subs(yf, 0),
           v - zf*diff(w, y) - wf.subs(yf, 0),
           w + vf.subs(yf, 0),
           diff(w, y) - diff(wf, yf)]
    assert all(simplify(ri) == 0 for ri in res)
    print('check_rigid_motions: passed')


# Kernels of the connection, written to the .pyx

#: x functions: name -> (side 'A'/'B', function 'f'/'r', field, derivative)
XFUNCS = {}
for AB in 'AB':
    for fn in 'fr':
        for p in FIELDS:
            XFUNCS['%s%s%s' % (fn, AB, p)] = (AB, fn, p, 0)
    XFUNCS['f%sw_xi' % AB] = (AB, 'f', 'w', 1)


def integrals(expr):
    r"""Replaces the products of the functions along x of the two sides by
    the names of their integrals, e.g. ``fAw_xi*fBu -> fAwxifBu``"""
    syms = [Symbol(k) for k in XFUNCS]
    expr = expand(expr)
    present = [x for x in syms if expr.has(x)]
    out = 0
    names = set()
    for monom, coeff in Poly(expr, *present).terms():
        pair = [x for x, e in zip(present, monom) if e == 1]
        assert len(pair) == 2 and sum(monom) == 2
        pair.sort(key=lambda s: XFUNCS[str(s)][0])
        name = ''.join(str(s).replace('_xi', 'xi') for s in pair)
        names.add(name)
        out += coeff*Symbol(name)
    return out, names


NAME_RE = re.compile(r'([fr])A([uvw])(xi)?([fr])B([uvw])(xi)?')


def integral_call(name):
    r"""Call of the integral ``name`` of Bardell's functions, e.g.
    ``fAwxifBu = integral_ffp(k, i, <flags of u>, <flags of w>)``"""
    fa, pa, da, fb, pb, db = NAME_RE.fullmatch(name).groups()
    sa = '' if fa == 'f' else 'f'
    sb = '' if fb == 'f' else 'f'
    ia = 'i' if sa == '' else 'i1'
    kb = 'k' if sb == '' else 'k1'
    bc = lambda p, s: ', '.join(t % (p, s) for t in
                                ('x1%s%s', 'x1%sr%s', 'x2%s%s', 'x2%sr%s'))
    if da and db:
        call = 'integral_fpfp(%s, %s, %s, %s)' % (ia, kb, bc(pa, sa),
                                                  bc(pb, sb))
    elif da:
        # int f'_A f_B = integral_ffp with the arguments swapped
        call = 'integral_ffp(%s, %s, %s, %s)' % (kb, ia, bc(pb, sb),
                                                 bc(pa, sa))
    elif db:
        call = 'integral_ffp(%s, %s, %s, %s)' % (ia, kb, bc(pa, sa),
                                                 bc(pb, sb))
    else:
        call = 'integral_ff(%s, %s, %s, %s)' % (ia, kb, bc(pa, sa),
                                                bc(pb, sb))
    return '%s = %s' % (name, call)


def cexpr(expr):
    r"""Cython source of ``expr``, expanded, the powers written as products,
    e.g. ``b**2 -> (b*b)``"""
    expr = expand(expr)
    return re.sub(r'(\w+)\*\*(\d+)',
                  lambda m: '(' + '*'.join([m.group(1)]*int(m.group(2))) + ')',
                  str(expr))


def entries(m):
    out = []
    names = set()
    for (i, j), mij in np.ndenumerate(np.array(m.tolist(), dtype=object)):
        if mij == 0:
            continue
        e, n = integrals(mij)
        names |= n
        out.append((i, j, cexpr(e)))
    return out, sorted(names)


BC_PARAMS = """          double x1u{s}, double x1ur{s}, double x2u{s}, double x2ur{s},
          double x1v{s}, double x1vr{s}, double x2v{s}, double x2vr{s},
          double x1w{s}, double x1wr{s}, double x2w{s}, double x2wr{s},
          double y1u{s}, double y1ur{s}, double y2u{s}, double y2ur{s},
          double y1v{s}, double y1vr{s}, double y2v{s}, double y2vr{s},
          double y1w{s}, double y1wr{s}, double y2w{s}, double y2wr{s},"""

BC_NAMES = ('x1u{s}, x1ur{s}, x2u{s}, x2ur{s}, x1v{s}, x1vr{s}, x2v{s}, '
            'x2vr{s}, x1w{s}, x1wr{s}, x2w{s}, x2wr{s}, y1u{s}, y1ur{s}, '
            'y2u{s}, y2ur{s}, y1v{s}, y1vr{s}, y2v{s}, y2vr{s}, y1w{s}, '
            'y1wr{s}, y2w{s}, y2wr{s}')

DOC_KT = """    kt, kr : float
        Translational and rotational penalty constants of the connection,
        force per unit area and force per unit length, see
        :func:`.calc_kt_kr`."""

DOC_SKIN = """    ys : float
        Coordinate `y` of the stiffener on the skin, length (arc length on
        a curved bay).
    a, b : float
        Dimensions of the skin along `x` and `y`, lengths.
    rinv : float
        Factor `1/r` of the terms `z v/r` and `v/r` of the kinematics of the
        face, ``1/r`` with the Sanders-Koiter kinematics on a curved bay,
        ``0.`` on a flat bay or with the Donnell kinematics, 1/length.
    zf : float
        Coordinate `z_f` of the face, measured from the middle surface of
        the skin, negative on the side of the flange, length."""

DOC_BC_SKIN = """    {names} : float
        Boundary flags of the approximation functions of the skin: the
        translation (``t``) and rotation (``r``) flags at the edges ``1`` and
        ``2`` along ``x`` and ``y`` of each field ``u``, ``v``, ``w`` used by
        the kernel, see :class:`.Shell`.""".format(names=BC_NAMES.format(s=''))

DOC_BC_FLANGE = """    {names} : float
        Boundary flags of the approximation functions of the flange, in the
        same order as those of the skin.""".format(names=BC_NAMES.format(s='f'))

DOC_SIZE = """    size : int
        Number of rows and columns of the matrix.
    row0, col0 : int
        Row and column of the matrix where the block starts."""

MODULE_DOC = r'''r"""
Kernels of the connection of the flange of the blade stiffener to the face
of the base

Penalty stiffness matrices of the connection between the face `z = z_f` of
the base, or of the skin without base, at `y = y_s` and the edge `\eta_f =
-1` of the flange of :class:`.BladeStiff2D`, a plate normal to the skin on
the side of negative `z`, used with the option ``face='lower'`` of the
stiffener: the block of the skin :func:`fkCss_face` and the coupling block
:func:`fkCsf_face`, as :class:`scipy.sparse.coo_matrix`; the block of the
flange is that of ``fkCff`` of the stiffener model. The degrees of freedom
of each term are ``u, v, w`` of the skin and ``u_f, v_f, w_f`` of the
flange, in its own axes. The module is written by
``theory/multidomain_panels/bladestiff2d_clt_face/bladestiff2d_clt_face.py``.

Notes
-----
The penalty energy of the connection is

.. math::

    U = \frac{1}{2} \int_0^a k_t \left[(u(z_f) - u_f)^2 + (v(z_f) -
    w_f)^2 + (w + v_f)^2\right] + k_r \left(w_{,y} - \frac{v}{r} -
    w_{f,y}\right)^2 \, dx

with the Kirchhoff-Love kinematics of the skin at the face, `u(z_f) = u -
z_f w_{,x}` and `v(z_f) = (1 + z_f/r) v - z_f w_{,y}`, the displacements
and `w_{,y}` of the skin being evaluated at `y = y_s` and those of the
flange at its edge `\eta_f = -1`. The factor `1/r` of the terms `z_f v/r`
and `v/r` is the argument ``rinv`` of the kernels: `1/r` with the
Sanders-Koiter kinematics [1]_ on a curved bay, with which the rigid
rotation of the cylinder about its axis leaves the connection unstrained,
`0` on a flat bay or with the Donnell kinematics. With `z_f = 0` the
kernels give those of the connection at the middle surface of the skin,
``bladestiff2d_clt_sanders`` (`1/r`) and ``bladestiff2d_clt_donnell``
(`0`). Each kernel gives the Hessian of one part of `U`.

References
----------
.. [1] Sanders, J. L., Nonlinear theories for thin shells, Quarterly of
   Applied Mathematics, 21(1), 21-36, 1963. https://doi.org/10.1090/qam/147023

"""'''

HEADER = """#cython: boundscheck=False
#cython: wraparound=False
#cython: cdivision=True
#cython: nonecheck=False
#cython: initializedcheck=False
#cython: profile=False
#cython: infer_types=False
"""

IMPORTS = """from scipy.sparse import coo_matrix
import numpy as np

from panels import INT, DOUBLE


cdef int DOF = 3
cdef int DOF1 = 3

cdef extern from 'bardell.hpp':
    double integral_ff(int i, int j, double x1t, double x1r, double x2t, double x2r,
                       double y1t, double y1r, double y2t, double y2r) nogil
    double integral_ffp(int i, int j, double x1t, double x1r, double x2t, double x2r,
                        double y1t, double y1r, double y2t, double y2r) nogil
    double integral_fpfp(int i, int j, double x1t, double x1r, double x2t, double x2r,
                         double y1t, double y1r, double y2t, double y2r) nogil

cdef extern from 'bardell_functions.hpp':
    double f(int i, double xi, double xi1t, double xi1r, double xi2t, double xi2r) nogil
    double fp(int i, double xi, double xi1t, double xi1r, double xi2t, double xi2r) nogil
"""

GTAB = """            gtab[0, j] = f(j, eta, y1u, y1ur, y2u, y2ur)
            gtab[1, j] = f(j, eta, y1v, y1vr, y2v, y2vr)
            gtab[2, j] = f(j, eta, y1w, y1wr, y2w, y2wr)
            gtab[3, j] = fp(j, eta, y1w, y1wr, y2w, y2wr)"""

GTABF = """            gtabf[0, {l}] = f({l}, -1., y1uf, y1urf, y2uf, y2urf)
            gtabf[1, {l}] = f({l}, -1., y1vf, y1vrf, y2vf, y2vrf)
            gtabf[2, {l}] = f({l}, -1., y1wf, y1wrf, y2wf, y2wrf)
            gtabf[3, {l}] = fp({l}, -1., y1wf, y1wrf, y2wf, y2wrf)"""

#: the quantities of the skin in the math of the docstrings
DOC_ROWS = """
    with the rows `\\boldsymbol{{S}}` of the approximation functions of the skin
    at `y = y_s`, those of the face

    .. math::

        \\boldsymbol{{S}}^u(z_f) = \\boldsymbol{{S}}^u - z_f
        \\boldsymbol{{S}}^w_{{,x}}, \\qquad \\boldsymbol{{S}}^v(z_f) = \\left(1 +
        z_f r^{{-1}}\\right) \\boldsymbol{{S}}^v - z_f \\boldsymbol{{S}}^w_{{,y}},
        \\qquad \\boldsymbol{{S}}_\\phi = \\boldsymbol{{S}}^w_{{,y}} - r^{{-1}}
        \\boldsymbol{{S}}^v

    `r^{{-1}}` being ``rinv``"""


def assembly(name, ents, indent):
    sp = ' '*indent
    lines = []
    for i, j, e in ents:
        lines += ['%sc += 1' % sp,
                  '%s%sr[c] = row+%d' % (sp, name, i),
                  '%s%sc[c] = col+%d' % (sp, name, j),
                  '%s%sv[c] += %s' % (sp, name, e)]
    return '\n'.join(lines)


def write_fkCss():
    ents, names = entries(kCss)
    return '''

def fkCss_face(double kt, double kr, double ys, double a, double b,
               double rinv, double zf, int m, int n,
{bcs}
               int size, int row0, int col0):
    r"""Penalty stiffness matrix of the connection at the face, block of the
    skin

    Block of the Ritz constants of the skin of the penalty stiffness
    matrix that connects the face `z = z_f` of the base, or of the skin, at
    `y = y_s` to the flange.

    Parameters
    ----------
{doc_kt}
{doc_skin}
    m, n : int
        Numbers of terms of the approximation of the skin along `x` and `y`.
{doc_bc}
{doc_size}

    Returns
    -------
    kCss : scipy.sparse.coo_matrix
        Matrix of shape ``(size, size)``. Only the upper
        triangle is assembled; the caller symmetrizes it.

    Notes
    -----
    Hessian of the penalty energy of the module with respect to the
    Ritz constants of the skin:

    .. math::

        \\boldsymbol{{K}}_{{ss}} = \\int_0^a k_t \\left[\\boldsymbol{{S}}^u(z_f)^\\top
        \\boldsymbol{{S}}^u(z_f) + \\boldsymbol{{S}}^v(z_f)^\\top
        \\boldsymbol{{S}}^v(z_f) + (\\boldsymbol{{S}}^w)^\\top
        \\boldsymbol{{S}}^w\\right] + k_r \\boldsymbol{{S}}_\\phi^\\top
        \\boldsymbol{{S}}_\\phi \\, dx
{doc_rows}.

    The integral along `x` is evaluated in closed form with the
    integrals of Bardell's functions, `dx = (a/2) d\\xi`, and the functions
    along `y` of the skin are evaluated at `\\eta_s = 2 y_s/b - 1`.

    """
    cdef double [:, ::1] gtab
    cdef int i, k, j, l, c, row, col
    cdef double eta

    cdef long [:] kCssr, kCssc
    cdef double [:] kCssv

    cdef double {names}
    cdef double gAu, gBu, gAv, gBv, gAw, gBw, gAw_eta, gBw_eta

    eta = 2*ys/b - 1.

    fdim = {nent}*m*n*m*n

    kCssr = np.zeros((fdim,), dtype=INT)
    kCssc = np.zeros((fdim,), dtype=INT)
    kCssv = np.zeros((fdim,), dtype=DOUBLE)

    gtab = np.zeros((4, n), dtype=DOUBLE)

    with nogil:
        # kCss
        c = -1
        # approximation functions evaluated once, see panels/dev/tabulate.py
        for j in range(n):
{gtab}

        for i in range(m):
            for k in range(m):
{ints}

                for j in range(n):
                    gAu = gtab[0, j]
                    gAv = gtab[1, j]
                    gAw = gtab[2, j]
                    gAw_eta = gtab[3, j]

                    for l in range(n):
                        row = row0 + DOF*(j*m + i)
                        col = col0 + DOF*(l*m + k)

                        #NOTE symmetry
                        if row > col:
                            continue

                        gBu = gtab[0, l]
                        gBv = gtab[1, l]
                        gBw = gtab[2, l]
                        gBw_eta = gtab[3, l]

{asm}

    kCss = coo_matrix((kCssv, (kCssr, kCssc)), shape=(size, size))

    return kCss
'''.format(bcs=BC_PARAMS.format(s='').replace('          ', '               '),
           doc_kt=DOC_KT, doc_skin=DOC_SKIN, doc_bc=DOC_BC_SKIN,
           doc_size=DOC_SIZE, doc_rows=DOC_ROWS.format(), names=', '.join(names),
           nent=len(ents), gtab=GTAB,
           ints='\n'.join(' '*16 + integral_call(nm) for nm in names),
           asm=assembly('kCss', ents, 24))


def write_fkCsf():
    ents, names = entries(kCsf)
    return '''

def fkCsf_face(double kt, double kr, double ys, double a, double b,
               double rinv, double zf, double bf, int m, int n, int m1, int n1,
{bcs}
{bcsf}
               int size, int row0, int col0):
    r"""Penalty stiffness matrix of the connection at the face, coupling
    block

    Block coupling the Ritz constants of the skin (rows) and of the flange
    (columns) of the penalty stiffness matrix of the connection at the face
    `z = z_f`, assembled in full.

    Parameters
    ----------
{doc_kt}
{doc_skin}
    bf : float
        Height of the flange, its width `b_f` along its own `y`, a length.
    m, n : int
        Numbers of terms of the approximation of the skin along `x` and `y`.
    m1, n1 : int
        Numbers of terms of the approximation of the flange.
{doc_bc}
{doc_bcf}
{doc_size}

    Returns
    -------
    kCsf : scipy.sparse.coo_matrix
        Matrix of shape ``(size, size)``. The block is assembled in full.

    Notes
    -----
    Mixed second derivative of the penalty energy of the module:

    .. math::

        \\boldsymbol{{K}}_{{sf}} = -\\int_0^a k_t \\left[\\boldsymbol{{S}}^u(z_f)^\\top
        \\boldsymbol{{S}}^{{u_f}} + \\boldsymbol{{S}}^v(z_f)^\\top
        \\boldsymbol{{S}}^{{w_f}} - (\\boldsymbol{{S}}^w)^\\top
        \\boldsymbol{{S}}^{{v_f}}\\right] + k_r \\boldsymbol{{S}}_\\phi^\\top
        \\boldsymbol{{S}}^{{w_f}}_{{,y}} \\, dx
{doc_rows}, and those of the flange at its edge `\\eta_f = -1`.

    The integral along `x` is evaluated in closed form with the
    integrals of Bardell's functions, `dx = (a/2) d\\xi`, and the functions
    along `y` of the skin are evaluated at `\\eta_s = 2 y_s/b - 1`.

    """
    cdef double [:, ::1] gtab, gtabf
    cdef int i, j, k1, l1, c, row, col
    cdef double eta

    cdef long [:] kCsfr, kCsfc
    cdef double [:] kCsfv

    cdef double {names}
    cdef double gAu, gAv, gAw, gAw_eta, sBu, sBv, sBw, sBw_eta

    eta = 2*ys/b - 1.

    fdim = {nent}*m*n*m1*n1

    kCsfr = np.zeros((fdim,), dtype=INT)
    kCsfc = np.zeros((fdim,), dtype=INT)
    kCsfv = np.zeros((fdim,), dtype=DOUBLE)

    gtab = np.zeros((4, n), dtype=DOUBLE)
    gtabf = np.zeros((4, n1), dtype=DOUBLE)

    with nogil:
        # kCsf
        c = -1
        # approximation functions evaluated once, see panels/dev/tabulate.py
        for j in range(n):
{gtab}
        for l1 in range(n1):
{gtabf}

        for i in range(m):
            for k1 in range(m1):
{ints}

                for j in range(n):
                    gAu = gtab[0, j]
                    gAv = gtab[1, j]
                    gAw = gtab[2, j]
                    gAw_eta = gtab[3, j]

                    for l1 in range(n1):
                        row = row0 + DOF1*(j*m + i)
                        col = col0 + DOF1*(l1*m1 + k1)

                        sBu = gtabf[0, l1]
                        sBv = gtabf[1, l1]
                        sBw = gtabf[2, l1]
                        sBw_eta = gtabf[3, l1]

{asm}

    kCsf = coo_matrix((kCsfv, (kCsfr, kCsfc)), shape=(size, size))

    return kCsf
'''.format(bcs=BC_PARAMS.format(s='').replace('          ', '               '),
           bcsf=BC_PARAMS.format(s='f').replace('          ', '               '),
           doc_kt=DOC_KT, doc_skin=DOC_SKIN, doc_bc=DOC_BC_SKIN,
           doc_bcf=DOC_BC_FLANGE, doc_size=DOC_SIZE,
           doc_rows=DOC_ROWS.format(), names=', '.join(names),
           nent=len(ents), gtab=GTAB, gtabf=GTABF.format(l='l1'),
           ints='\n'.join(' '*16 + integral_call(nm) for nm in names),
           asm=assembly('kCsf', ents, 24))


def write_pyx(path=PYX):
    text = HEADER + MODULE_DOC + '\n' + IMPORTS + write_fkCss() + write_fkCsf()
    with open(path, 'w', newline='\n') as f:
        f.write(text)
    print('written', path)


if __name__ == '__main__':
    import sys
    check_reference_surface()
    check_kCff_unchanged()
    check_rigid_motions()
    out = sys.argv[1] if len(sys.argv) > 1 else PYX
    write_pyx(out)
