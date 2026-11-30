#cython: boundscheck=False
#cython: wraparound=False
#cython: cdivision=True
#cython: nonecheck=False
#cython: initializedcheck=False
#cython: profile=False
#cython: infer_types=False
r"""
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

"""
from scipy.sparse import coo_matrix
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


def fkCss_face(double kt, double kr, double ys, double a, double b,
               double rinv, double zf, int m, int n,
               double x1u, double x1ur, double x2u, double x2ur,
               double x1v, double x1vr, double x2v, double x2vr,
               double x1w, double x1wr, double x2w, double x2wr,
               double y1u, double y1ur, double y2u, double y2ur,
               double y1v, double y1vr, double y2v, double y2vr,
               double y1w, double y1wr, double y2w, double y2wr,
               int size, int row0, int col0):
    r"""Penalty stiffness matrix of the connection at the face, block of the
    skin

    Block of the Ritz constants of the skin of the penalty stiffness
    matrix that connects the face `z = z_f` of the base, or of the skin, at
    `y = y_s` to the flange.

    Parameters
    ----------
    kt, kr : float
        Translational and rotational penalty constants of the connection,
        force per unit area and force per unit length, see
        :func:`.calc_kt_kr`.
    ys : float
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
        the skin, negative on the side of the flange, length.
    m, n : int
        Numbers of terms of the approximation of the skin along `x` and `y`.
    x1u, x1ur, x2u, x2ur, x1v, x1vr, x2v, x2vr, x1w, x1wr, x2w, x2wr, y1u, y1ur, y2u, y2ur, y1v, y1vr, y2v, y2vr, y1w, y1wr, y2w, y2wr : float
        Boundary flags of the approximation functions of the skin: the
        translation (``t``) and rotation (``r``) flags at the edges ``1`` and
        ``2`` along ``x`` and ``y`` of each field ``u``, ``v``, ``w`` used by
        the kernel, see :class:`.Shell`.
    size : int
        Number of rows and columns of the matrix.
    row0, col0 : int
        Row and column of the matrix where the block starts.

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

        \boldsymbol{K}_{ss} = \int_0^a k_t \left[\boldsymbol{S}^u(z_f)^\top
        \boldsymbol{S}^u(z_f) + \boldsymbol{S}^v(z_f)^\top
        \boldsymbol{S}^v(z_f) + (\boldsymbol{S}^w)^\top
        \boldsymbol{S}^w\right] + k_r \boldsymbol{S}_\phi^\top
        \boldsymbol{S}_\phi \, dx

    with the rows `\boldsymbol{S}` of the approximation functions of the skin
    at `y = y_s`, those of the face

    .. math::

        \boldsymbol{S}^u(z_f) = \boldsymbol{S}^u - z_f
        \boldsymbol{S}^w_{,x}, \qquad \boldsymbol{S}^v(z_f) = \left(1 +
        z_f r^{-1}\right) \boldsymbol{S}^v - z_f \boldsymbol{S}^w_{,y},
        \qquad \boldsymbol{S}_\phi = \boldsymbol{S}^w_{,y} - r^{-1}
        \boldsymbol{S}^v

    `r^{-1}` being ``rinv``.

    The integral along `x` is evaluated in closed form with the
    integrals of Bardell's functions, `dx = (a/2) d\xi`, and the functions
    along `y` of the skin are evaluated at `\eta_s = 2 y_s/b - 1`.

    """
    cdef double [:, ::1] gtab
    cdef int i, k, j, l, c, row, col
    cdef double eta

    cdef long [:] kCssr, kCssc
    cdef double [:] kCssv

    cdef double fAufBu, fAufBwxi, fAvfBv, fAvfBw, fAwfBv, fAwfBw, fAwxifBu, fAwxifBwxi
    cdef double gAu, gBu, gAv, gBv, gAw, gBw, gAw_eta, gBw_eta

    eta = 2*ys/b - 1.

    fdim = 7*m*n*m*n

    kCssr = np.zeros((fdim,), dtype=INT)
    kCssc = np.zeros((fdim,), dtype=INT)
    kCssv = np.zeros((fdim,), dtype=DOUBLE)

    gtab = np.zeros((4, n), dtype=DOUBLE)

    with nogil:
        # kCss
        c = -1
        # approximation functions evaluated once, see panels/dev/tabulate.py
        for j in range(n):
            gtab[0, j] = f(j, eta, y1u, y1ur, y2u, y2ur)
            gtab[1, j] = f(j, eta, y1v, y1vr, y2v, y2vr)
            gtab[2, j] = f(j, eta, y1w, y1wr, y2w, y2wr)
            gtab[3, j] = fp(j, eta, y1w, y1wr, y2w, y2wr)

        for i in range(m):
            for k in range(m):
                fAufBu = integral_ff(i, k, x1u, x1ur, x2u, x2ur, x1u, x1ur, x2u, x2ur)
                fAufBwxi = integral_ffp(i, k, x1u, x1ur, x2u, x2ur, x1w, x1wr, x2w, x2wr)
                fAvfBv = integral_ff(i, k, x1v, x1vr, x2v, x2vr, x1v, x1vr, x2v, x2vr)
                fAvfBw = integral_ff(i, k, x1v, x1vr, x2v, x2vr, x1w, x1wr, x2w, x2wr)
                fAwfBv = integral_ff(i, k, x1w, x1wr, x2w, x2wr, x1v, x1vr, x2v, x2vr)
                fAwfBw = integral_ff(i, k, x1w, x1wr, x2w, x2wr, x1w, x1wr, x2w, x2wr)
                fAwxifBu = integral_ffp(k, i, x1u, x1ur, x2u, x2ur, x1w, x1wr, x2w, x2wr)
                fAwxifBwxi = integral_fpfp(i, k, x1w, x1wr, x2w, x2wr, x1w, x1wr, x2w, x2wr)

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

                        c += 1
                        kCssr[c] = row+0
                        kCssc[c] = col+0
                        kCssv[c] += a*fAufBu*gAu*gBu*kt/2
                        c += 1
                        kCssr[c] = row+0
                        kCssc[c] = col+2
                        kCssv[c] += -fAufBwxi*gAu*gBw*kt*zf
                        c += 1
                        kCssr[c] = row+1
                        kCssc[c] = col+1
                        kCssv[c] += a*fAvfBv*gAv*gBv*kr*(rinv*rinv)/2 + a*fAvfBv*gAv*gBv*kt*(rinv*rinv)*(zf*zf)/2 + a*fAvfBv*gAv*gBv*kt*rinv*zf + a*fAvfBv*gAv*gBv*kt/2
                        c += 1
                        kCssr[c] = row+1
                        kCssc[c] = col+2
                        kCssv[c] += -a*fAvfBw*gAv*gBw_eta*kr*rinv/b - a*fAvfBw*gAv*gBw_eta*kt*rinv*(zf*zf)/b - a*fAvfBw*gAv*gBw_eta*kt*zf/b
                        c += 1
                        kCssr[c] = row+2
                        kCssc[c] = col+0
                        kCssv[c] += -fAwxifBu*gAw*gBu*kt*zf
                        c += 1
                        kCssr[c] = row+2
                        kCssc[c] = col+1
                        kCssv[c] += -a*fAwfBv*gAw_eta*gBv*kr*rinv/b - a*fAwfBv*gAw_eta*gBv*kt*rinv*(zf*zf)/b - a*fAwfBv*gAw_eta*gBv*kt*zf/b
                        c += 1
                        kCssr[c] = row+2
                        kCssc[c] = col+2
                        kCssv[c] += a*fAwfBw*gAw*gBw*kt/2 + 2*a*fAwfBw*gAw_eta*gBw_eta*kr/(b*b) + 2*a*fAwfBw*gAw_eta*gBw_eta*kt*(zf*zf)/(b*b) + 2*fAwxifBwxi*gAw*gBw*kt*(zf*zf)/a

    kCss = coo_matrix((kCssv, (kCssr, kCssc)), shape=(size, size))

    return kCss


def fkCsf_face(double kt, double kr, double ys, double a, double b,
               double rinv, double zf, double bf, int m, int n, int m1, int n1,
               double x1u, double x1ur, double x2u, double x2ur,
               double x1v, double x1vr, double x2v, double x2vr,
               double x1w, double x1wr, double x2w, double x2wr,
               double y1u, double y1ur, double y2u, double y2ur,
               double y1v, double y1vr, double y2v, double y2vr,
               double y1w, double y1wr, double y2w, double y2wr,
               double x1uf, double x1urf, double x2uf, double x2urf,
               double x1vf, double x1vrf, double x2vf, double x2vrf,
               double x1wf, double x1wrf, double x2wf, double x2wrf,
               double y1uf, double y1urf, double y2uf, double y2urf,
               double y1vf, double y1vrf, double y2vf, double y2vrf,
               double y1wf, double y1wrf, double y2wf, double y2wrf,
               int size, int row0, int col0):
    r"""Penalty stiffness matrix of the connection at the face, coupling
    block

    Block coupling the Ritz constants of the skin (rows) and of the flange
    (columns) of the penalty stiffness matrix of the connection at the face
    `z = z_f`, assembled in full.

    Parameters
    ----------
    kt, kr : float
        Translational and rotational penalty constants of the connection,
        force per unit area and force per unit length, see
        :func:`.calc_kt_kr`.
    ys : float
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
        the skin, negative on the side of the flange, length.
    bf : float
        Height of the flange, its width `b_f` along its own `y`, a length.
    m, n : int
        Numbers of terms of the approximation of the skin along `x` and `y`.
    m1, n1 : int
        Numbers of terms of the approximation of the flange.
    x1u, x1ur, x2u, x2ur, x1v, x1vr, x2v, x2vr, x1w, x1wr, x2w, x2wr, y1u, y1ur, y2u, y2ur, y1v, y1vr, y2v, y2vr, y1w, y1wr, y2w, y2wr : float
        Boundary flags of the approximation functions of the skin: the
        translation (``t``) and rotation (``r``) flags at the edges ``1`` and
        ``2`` along ``x`` and ``y`` of each field ``u``, ``v``, ``w`` used by
        the kernel, see :class:`.Shell`.
    x1uf, x1urf, x2uf, x2urf, x1vf, x1vrf, x2vf, x2vrf, x1wf, x1wrf, x2wf, x2wrf, y1uf, y1urf, y2uf, y2urf, y1vf, y1vrf, y2vf, y2vrf, y1wf, y1wrf, y2wf, y2wrf : float
        Boundary flags of the approximation functions of the flange, in the
        same order as those of the skin.
    size : int
        Number of rows and columns of the matrix.
    row0, col0 : int
        Row and column of the matrix where the block starts.

    Returns
    -------
    kCsf : scipy.sparse.coo_matrix
        Matrix of shape ``(size, size)``. The block is assembled in full.

    Notes
    -----
    Mixed second derivative of the penalty energy of the module:

    .. math::

        \boldsymbol{K}_{sf} = -\int_0^a k_t \left[\boldsymbol{S}^u(z_f)^\top
        \boldsymbol{S}^{u_f} + \boldsymbol{S}^v(z_f)^\top
        \boldsymbol{S}^{w_f} - (\boldsymbol{S}^w)^\top
        \boldsymbol{S}^{v_f}\right] + k_r \boldsymbol{S}_\phi^\top
        \boldsymbol{S}^{w_f}_{,y} \, dx

    with the rows `\boldsymbol{S}` of the approximation functions of the skin
    at `y = y_s`, those of the face

    .. math::

        \boldsymbol{S}^u(z_f) = \boldsymbol{S}^u - z_f
        \boldsymbol{S}^w_{,x}, \qquad \boldsymbol{S}^v(z_f) = \left(1 +
        z_f r^{-1}\right) \boldsymbol{S}^v - z_f \boldsymbol{S}^w_{,y},
        \qquad \boldsymbol{S}_\phi = \boldsymbol{S}^w_{,y} - r^{-1}
        \boldsymbol{S}^v

    `r^{-1}` being ``rinv``, and those of the flange at its edge `\eta_f = -1`.

    The integral along `x` is evaluated in closed form with the
    integrals of Bardell's functions, `dx = (a/2) d\xi`, and the functions
    along `y` of the skin are evaluated at `\eta_s = 2 y_s/b - 1`.

    """
    cdef double [:, ::1] gtab, gtabf
    cdef int i, j, k1, l1, c, row, col
    cdef double eta

    cdef long [:] kCsfr, kCsfc
    cdef double [:] kCsfv

    cdef double fAurBu, fAvrBw, fAwrBv, fAwrBw, fAwxirBu
    cdef double gAu, gAv, gAw, gAw_eta, sBu, sBv, sBw, sBw_eta

    eta = 2*ys/b - 1.

    fdim = 5*m*n*m1*n1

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
            gtab[0, j] = f(j, eta, y1u, y1ur, y2u, y2ur)
            gtab[1, j] = f(j, eta, y1v, y1vr, y2v, y2vr)
            gtab[2, j] = f(j, eta, y1w, y1wr, y2w, y2wr)
            gtab[3, j] = fp(j, eta, y1w, y1wr, y2w, y2wr)
        for l1 in range(n1):
            gtabf[0, l1] = f(l1, -1., y1uf, y1urf, y2uf, y2urf)
            gtabf[1, l1] = f(l1, -1., y1vf, y1vrf, y2vf, y2vrf)
            gtabf[2, l1] = f(l1, -1., y1wf, y1wrf, y2wf, y2wrf)
            gtabf[3, l1] = fp(l1, -1., y1wf, y1wrf, y2wf, y2wrf)

        for i in range(m):
            for k1 in range(m1):
                fAurBu = integral_ff(i, k1, x1u, x1ur, x2u, x2ur, x1uf, x1urf, x2uf, x2urf)
                fAvrBw = integral_ff(i, k1, x1v, x1vr, x2v, x2vr, x1wf, x1wrf, x2wf, x2wrf)
                fAwrBv = integral_ff(i, k1, x1w, x1wr, x2w, x2wr, x1vf, x1vrf, x2vf, x2vrf)
                fAwrBw = integral_ff(i, k1, x1w, x1wr, x2w, x2wr, x1wf, x1wrf, x2wf, x2wrf)
                fAwxirBu = integral_ffp(k1, i, x1uf, x1urf, x2uf, x2urf, x1w, x1wr, x2w, x2wr)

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

                        c += 1
                        kCsfr[c] = row+0
                        kCsfc[c] = col+0
                        kCsfv[c] += -a*fAurBu*gAu*kt*sBu/2
                        c += 1
                        kCsfr[c] = row+1
                        kCsfc[c] = col+2
                        kCsfv[c] += -a*fAvrBw*gAv*kt*rinv*sBw*zf/2 - a*fAvrBw*gAv*kt*sBw/2 + a*fAvrBw*gAv*kr*rinv*sBw_eta/bf
                        c += 1
                        kCsfr[c] = row+2
                        kCsfc[c] = col+0
                        kCsfv[c] += fAwxirBu*gAw*kt*sBu*zf
                        c += 1
                        kCsfr[c] = row+2
                        kCsfc[c] = col+1
                        kCsfv[c] += a*fAwrBv*gAw*kt*sBv/2
                        c += 1
                        kCsfr[c] = row+2
                        kCsfc[c] = col+2
                        kCsfv[c] += a*fAwrBw*gAw_eta*kt*sBw*zf/b - 2*a*fAwrBw*gAw_eta*kr*sBw_eta/(b*bf)

    kCsf = coo_matrix((kCsfv, (kCsfr, kCsfc)), shape=(size, size))

    return kCsf
