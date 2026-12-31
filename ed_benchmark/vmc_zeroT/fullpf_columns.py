"""Ordered complex128 row updates for Pfaffian elimination and derivatives.

Only vectorize independent columns. The caller owns the destination, which
must be disjoint from its sources. No reassociation or fast-math flags.
"""
from llvmlite import ir
from numba import types
from numba.extending import intrinsic, overload


def _pair_update(row, left, right, begin, end, u, v):
    """Update independent columns [begin,end), including strided views."""
    for j in range(begin, end):
        row[j] += u*left[j] - v*right[j]


def _add_tail(dst, src, z):
    """Add z * src into the first len(src) columns of dst."""
    for j in range(len(src)):
        dst[j] += z*src[j]


def _contiguous(*arrays):
    return all(isinstance(a, types.Array) and a.ndim == 1 and
               a.layout == 'C' and a.dtype == types.complex128 for a in arrays)


def _four_columns(context, builder, sig, args, index, pair):
    # LLVM may lower this to narrower instructions. Never read past a
    # row, require special alignment, or combine neighboring sums.
    vec = ir.VectorType(ir.DoubleType(), 8)
    mask = ir.VectorType(ir.IntType(32), 8)
    zero = ir.Constant(ir.IntType(32), 0)

    def ptr(i):
        a = context.make_array(sig.args[i])(context, builder, value=args[i])
        return builder.bitcast(builder.gep(a.data, [index]), vec.as_pointer())

    def product(i, factor):
        # (x_r, x_i) * z_r + (x_i, x_r) * (-z_i, z_i)
        x = builder.load(ptr(i), align=1)
        real = builder.extract_value(factor, 0)
        imag = builder.extract_value(factor, 1)
        re = builder.insert_element(ir.Constant(vec, ir.Undefined), real, zero)
        re = builder.shuffle_vector(re, re, ir.Constant(mask, [0]*8))
        im = builder.insert_element(ir.Constant(vec, ir.Undefined), builder.fneg(imag), zero)
        im = builder.insert_element(im, imag, ir.Constant(ir.IntType(32), 1))
        im = builder.shuffle_vector(im, im, ir.Constant(mask, [0, 1]*4))
        swap = builder.shuffle_vector(x, x, ir.Constant(mask, [1, 0, 3, 2, 5, 4, 7, 6]))
        return builder.fadd(builder.fmul(x, re), builder.fmul(swap, im))

    dst = ptr(0)
    if pair:
        change = builder.fsub(product(1, args[4]), product(2, args[5]))
    else:
        change = product(1, args[3])
    builder.store(builder.fadd(builder.load(dst, align=1), change), dst, align=1)
    return context.get_dummy_value()


@intrinsic
def _pair_four(typingctx, row, left, right, index, u, v):
    def codegen(context, builder, sig, args):
        return _four_columns(context, builder, sig, args, args[3], True)
    return types.void(row, left, right, index, u, v), codegen


@intrinsic
def _add_four(typingctx, dst, src, index, z):
    def codegen(context, builder, sig, args):
        return _four_columns(context, builder, sig, args, args[2], False)
    return types.void(dst, src, index, z), codegen


# Keep this call boundary. Forced IR inlining in nested derivative loops
# can remove the final valid-row store on Numba 0.68.1.
@overload(_add_tail)
def _add_impl(dst, src, z):
    if z != types.complex128 or not _contiguous(dst, src):
        return _add_tail

    def impl(dst, src, z):
        n = len(src)
        stop = n - n % 4
        for j in range(0, stop, 4):
            _add_four(dst, src, j, z)
        for j in range(stop, n):
            dst[j] += z*src[j]
    return impl


@overload(_pair_update, inline='always')
def _pair_impl(row, left, right, begin, end, u, v):
    # The input rows and the destination never overlap in a skew update.
    # Require unit-stride complex128 arrays at compile time. In particular
    # a column-major matrix row and non-unit slices must take the scalar path.
    if (u != types.complex128 or v != types.complex128
            or not _contiguous(row, left, right)):
        return _pair_update

    def impl(row, left, right, begin, end, u, v):
        start = begin + (end-begin) % 4
        for j in range(begin, start):
            row[j] += u*left[j] - v*right[j]
        for j in range(start, end, 4):
            _pair_four(row, left, right, j, u, v)
    return impl
