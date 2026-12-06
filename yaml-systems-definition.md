# yaml system definitions

## types

- scalars x
- vectors x[]
- matrices A\[,\]

> [!question] do we allow for higher dimensional tensors?

## operations

### mathematical concepts

- +,-,*,/
- **, sqrt
- exp log
- sin, cos, tan, asin, acos, atan, atan2
- sinh, cosh, tanh, asinh, acosh, atanh
- abs, sign, min, max, clip, sigmoid

### notation

- indexing x\[1\], A\[1,2\], slicing x\[2:4\]
- dot(), cross()
- matrix mult @
- transpose transpose(A)
- trace tr(A)
- norm_type()

> [!question] L1, L2, what else?

- sum vector elements sum(x)
- solve Ax=b solve(A,b)

## constants

- e
- pi
- g
