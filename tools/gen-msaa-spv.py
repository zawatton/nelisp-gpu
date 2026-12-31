#!/usr/bin/env python3
"""Assemble the SPIR-V modules that move 4-sample images to and from a buffer.

Writes host/vkmsaa_spv.h; no shader compiler is needed.  The buffer holds three
words per sample (RGBA8 colour, 24 bit depth, stencil) at index
((y * width + x) * 4 + sample) * 3.  On the way back the depth of a sample is
written only when bit 31 of its depth word is set: the conversion from float
does not give back the 24 bits exactly on all hardware, so what did not change
is left alone.
"""
import os
import struct


class Module:
    def __init__(self):
        self.n = 1
        self.head, self.deco, self.types, self.code = [], [], [], []
        self.cache = {}

    def id(self):
        self.n += 1
        return self.n - 1

    @staticmethod
    def ins(where, op, *args):
        where.append(((len(args) + 1) << 16) | op)
        where.extend(args)

    def t(self, op, *args):
        key = (op,) + args
        if key not in self.cache:
            r = self.id()
            self.ins(self.types, op, r, *args)
            self.cache[key] = r
        return self.cache[key]

    def const(self, value):
        key = ("c", value)
        if key not in self.cache:
            r = self.id()
            self.ins(self.types, 43, self.u32(), r, value)
            self.cache[key] = r
        return self.cache[key]

    def fconst(self, value):
        r = self.id()
        self.ins(self.types, 43, self.f32(), r, struct.unpack("<I", struct.pack("<f", value))[0])
        return r

    def u32(self):
        return self.t(21, 32, 0)

    def f32(self):
        return self.t(22, 32)

    def vec(self, of, n):
        return self.t(23, of, n)

    def ptr(self, storage, of):
        return self.t(32, storage, of)

    def var(self, storage, of, *decorations):
        r = self.id()
        self.ins(self.types, 59, self.ptr(storage, of), r, storage)
        for d in decorations:
            self.ins(self.deco, 71, r, *d)
        return r

    def op(self, opcode, type_, *args):
        r = self.id()
        self.ins(self.code, opcode, type_, r, *args)
        return r

    def load(self, type_, pointer):
        return self.op(61, type_, pointer)

    def store(self, pointer, value):
        self.ins(self.code, 62, pointer, value)

    def part(self, type_, value, i):
        return self.op(81, type_, value, i)

    def buffer(self, binding, readonly):
        array = self.id()
        self.ins(self.types, 29, array, self.u32())
        block = self.id()
        self.ins(self.types, 30, block, array)
        self.ins(self.deco, 71, array, 6, 4)
        self.ins(self.deco, 71, block, 3)
        self.ins(self.deco, 72, block, 0, 35, 0)
        if readonly:
            self.ins(self.deco, 72, block, 0, 24)
        return self.var(2, block, (34, 0), (33, binding))

    def push(self, count):
        block = self.id()
        self.ins(self.types, 30, block, *([self.u32()] * count))
        self.ins(self.deco, 71, block, 2)
        for i in range(count):
            self.ins(self.deco, 72, block, i, 35, 4 * i)
        return self.var(9, block)

    def pushed(self, block, i):
        p = self.op(65, self.ptr(9, self.u32()), block, self.const(i))
        return self.load(self.u32(), p)

    def index(self, x, y, width, sample):
        u = self.u32()
        row = self.op(132, u, y, width)
        pixel = self.op(128, u, row, x)
        four = self.op(132, u, pixel, self.const(4))
        return self.op(132, u, self.op(128, u, four, sample), self.const(3))

    def word(self, buffer, base, k):
        at = self.op(128, self.u32(), base, self.const(k))
        return self.op(65, self.ptr(2, self.u32()), buffer, self.const(0), at)

    def words(self, model, main, interface, modes, ext):
        name = list(struct.unpack("<2I", b"main\0\0\0\0"))
        std = list(struct.unpack("<4I", b"GLSL.std.450\0\0\0\0"))
        out = [0x07230203, 0x00010000, 0, self.n, 0]
        self.ins(out, 17, 1)
        self.ins(out, 11, ext, *std)
        self.ins(out, 14, 0, 1)
        self.ins(out, 15, model, main, *name, *interface)
        for mode in modes:
            self.ins(out, 16, main, *mode)
        return out + self.deco + self.types + self.code

    def begin(self):
        void = self.t(19)
        fn = self.t(33, void)
        main, label = self.id(), self.id()
        self.ins(self.code, 54, void, main, 0, fn)
        self.ins(self.code, 248, label)
        return main

    def end(self):
        self.ins(self.code, 253)
        self.ins(self.code, 56)


def read_module():
    m = Module()
    ext = m.id()
    u, f = m.u32(), m.f32()
    uvec3, ivec2 = m.vec(u, 3), m.vec(u, 2)
    fvec4, uvec4 = m.vec(f, 4), m.vec(u, 4)
    images = []
    for binding, sampled in enumerate((f, f, u)):
        image = m.t(25, sampled, 1, 0, 0, 1, 1, 0)
        combined = m.t(27, image)
        images.append((image, combined, m.var(0, combined, (34, 0), (33, binding))))
    out = m.buffer(3, False)
    push = m.push(1)
    gid = m.var(1, uvec3, (11, 28))
    main = m.begin()
    g = m.load(uvec3, gid)
    x, y, s = (m.part(u, g, i) for i in range(3))
    at = m.op(80, ivec2, x, y)
    texels = []
    for (image, combined, var), result in zip(images, (fvec4, fvec4, uvec4)):
        loaded = m.op(100, image, m.load(combined, var))
        texels.append(m.op(95, result, loaded, at, 0x40, s))
    base = m.index(x, y, m.pushed(push, 0), s)
    color = m.op(12, u, ext, 55, texels[0])
    depth = m.op(133, f, m.part(f, texels[1], 0), m.fconst(16777215.0))
    depth = m.op(109, u, m.op(12, f, ext, 2, depth))
    stencil = m.part(u, texels[2], 0)
    for k, value in enumerate((color, depth, stencil)):
        m.store(m.word(out, base, k), value)
    m.end()
    return m.words(5, main, [gid], [(17, 1, 1, 1)], ext)


def vertex_module():
    m = Module()
    ext = m.id()
    u, f = m.u32(), m.f32()
    fvec4 = m.vec(f, 4)
    index = m.var(1, u, (11, 42))
    position = m.var(3, fvec4, (11, 0))
    main = m.begin()
    i = m.load(u, index)
    two = m.const(2)
    xy = [m.op(199, u, m.op(196, u, i, m.const(1)), two), m.op(199, u, i, two)]
    xy = [m.op(131, f, m.op(133, f, m.op(112, f, c), m.fconst(2.0)), m.fconst(1.0)) for c in xy]
    m.store(position, m.op(80, fvec4, xy[0], xy[1], m.fconst(0.0), m.fconst(1.0)))
    m.end()
    return m.words(0, main, [index, position], [], ext)


def write_module():
    m = Module()
    ext = m.id()
    u, f, boolean = m.u32(), m.f32(), m.t(20)
    fvec4 = m.vec(f, 4)
    data = m.buffer(3, True)
    push = m.push(4)
    coord = m.var(1, fvec4, (11, 15))
    color = m.var(3, fvec4, (30, 0))
    depth = m.var(3, f, (11, 22))
    main = m.begin()
    p = m.load(fvec4, coord)
    x, y = (m.op(109, u, m.part(f, p, i)) for i in range(2))
    base = m.index(x, y, m.pushed(push, 0), m.pushed(push, 1))
    words = [m.load(u, m.word(data, base, k)) for k in range(3)]
    bit = m.pushed(push, 2)
    zero = m.const(0)
    wanted = m.op(171, boolean, bit, zero)
    first = m.op(170, boolean, m.pushed(push, 3), m.const(1))
    tested = m.op(169, u, first, words[1], words[2])
    missing = m.op(170, boolean, m.op(199, u, tested, bit), zero)
    drop = m.op(167, boolean, wanted, missing)
    kill, merge = m.id(), m.id()
    m.ins(m.code, 247, merge, 0)
    m.ins(m.code, 250, drop, kill, merge)
    m.ins(m.code, 248, kill)
    m.ins(m.code, 252)
    m.ins(m.code, 248, merge)
    m.store(color, m.op(12, fvec4, ext, 64, words[0]))
    low = m.op(199, u, words[1], m.const(0xFFFFFF))
    m.store(depth, m.op(136, f, m.op(112, f, low), m.fconst(16777215.0)))
    m.end()
    return m.words(4, main, [coord, color, depth], [(7,), (12,)], ext)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "host", "vkmsaa_spv.h"), "w") as out:
        out.write("/* Generated by tools/gen-msaa-spv.py; do not edit. */\n")
        for name, words in (("read", read_module()), ("vertex", vertex_module()),
                            ("write", write_module())):
            out.write("static const uint32_t g_msaa_%s_spv[]={\n" % name)
            for i in range(0, len(words), 8):
                out.write(" " + "".join("0x%08x," % w for w in words[i:i + 8]) + "\n")
            out.write("};\n")


if __name__ == "__main__":
    main()
