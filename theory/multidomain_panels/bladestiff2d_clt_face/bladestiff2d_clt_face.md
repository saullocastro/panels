# Flange of a blade stiffener with a 2D flange tied to the face of the base (`bladestiff2d_clt_face`)

Derivation and kernels: `bladestiff2d_clt_face.py` (sympy, run `python
bladestiff2d_clt_face.py`), which checks the derivation symbolically
(`check_reference_surface`, `check_kCff_unchanged`, `check_rigid_motions`)
and writes `panels/stiffener/models/bladestiff2d_clt_face.pyx`, the kernels
`kCss: fkCss_face`, `kCsf: fkCsf_face`. They are used by `BladeStiff2D`
with the option `face='lower'`, for both models
(`'bladestiff2d_clt_donnell'` and `'bladestiff2d_clt_sanders'`); the block
of the flange `kCff` is the `fkCff` of the model.

## Model

The flange of `BladeStiff2D` lies on the side of negative `z` of the skin
(inside a cylinder), below the base when there is one:

                 || --> flange (plate, height bf from the face)
               ======  --> base (thickness hb), lower face z = zf
      =========================  --> skin (thickness h)

With `face='lower'` its edge `eta_f = -1` is tied to the face of the base
on the side of the flange, `zf = -(h/2 + hb)`, or to the lower face of the
skin without base, `zf = -h/2`, `zf` being measured from the middle surface
of the skin, and `bf` is the height from that face. With the default
`face=None` the edge is tied to the middle surface of the skin
(`../bladestiff2d_clt_donnell`, `../bladestiff2d_clt_sanders`).

## Kinematics of the face

The skin and the base share the Ritz constants of the bay. The points of
the face follow the Kirchhoff-Love kinematics of the skin:

    u(zf) = u - zf w,x
    v(zf) = (1 + zf rinv) v - zf w,y
    w(zf) = w
    -phiy = w,y - rinv v

with `rinv = 1/r`, the Sanders-Koiter term `z v/r`, on a curved bay
(`kinematics='sanders'`, the default, for both models), and `rinv = 0` on a
flat bay or with `kinematics='model'` and the model
`'bladestiff2d_clt_donnell'`. These are the quantities of the connection
`'BFycte'` with the key `'face'` of `MultiDomain`
(`panels/multidomain/connections/kCBFycte_face.py`,
`../../multidomain_penalization/bfycte_face.py`) for a skin with 3 DOFs.

## Connection

    U = 1/2 int_0^a [kt (u(zf) - uf)^2 + kt (v(zf) - wf)^2 + kt (w + vf)^2
                     + kr (w,y - rinv v - wf,y)^2] dx

gives the blocks `kCss` (skin) and `kCsf` (coupling, assembled in full).
`w,x = (2/a) w,xi` adds the integrals `integral_ffp` and `integral_fpfp` of
Bardell's functions to the `integral_ff` of the connection at the middle
surface. The penalty constants are those of
`panels.multidomain.connections.calc_kt_kr` of type `'ycte'`.

## Checks

- `zf = 0` gives the blocks of `../bladestiff2d_clt_sanders` (`rinv = 1/r`)
  and of `../bladestiff2d_clt_donnell` (`rinv = 0`); `kCff` does not depend
  on `zf` and `rinv`.
- The six rigid motions (three translations, three rotations) of the
  cylinder with `rinv = 1/r`, and of the flat bay with `rinv = 0`, the
  flange moving rigidly with its root at the face, give zero residuals of
  the four connected quantities. With `rinv = 0` on a cylinder the rotation
  `alpha` about the axis leaves the residuals `-zf alpha` of `v(zf) = wf`
  and `alpha` of the rotation, as `'BFycte'` with `kinematics='model'`
  (`BladeStiff2D` then issues a `UserWarning`).

## References

- Sanders, J. L., "Nonlinear theories for thin shells", Quarterly of
  Applied Mathematics, 21(1), 21-36, 1963. https://doi.org/10.1090/qam/147023
