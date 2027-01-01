"""Hash-consed mathematical intermediate representation (MIR).

The store interns immutable expression nodes.  Syntax-level sharing makes the
representation compact; addition and multiplication are canonicalised as
sorted n-ary nodes so that associativity and commutativity never consume a
reasoning step.  Domain semantics are attached separately in ``guards.py``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction

MAX_INT = 10**9
MAX_SOURCE = 1024
# Cap on the hash-consed logical tree size of any expression node.  This keeps
# explosive rewrite branches (for example repeated differentiation) catchable
# as MIRError instead of exhausting memory while assembling huge sexps.
MAX_NODE_SIZE = 2048
NAME = __import__("re").compile(r"^[A-Za-z_][A-Za-z0-9_]{0,23}$")
NARY = frozenset({"add", "mul"})
UNARY = frozenset({"neg", "sqrt", "log", "exp", "sin", "cos"})
BINARY = frozenset({"div"})
ALL_OPS = NARY | UNARY | BINARY | {"num", "var", "pow"}


class MIRError(ValueError):
    """Malformed MIR construction or serialization."""


@dataclass(frozen=True, slots=True)
class Node:
    id: int
    op: str
    args: tuple[int, ...]
    value: str | Fraction | int | None
    sexp: str
    size: int
    depth: int


class Store:
    """Interning expression store.  Node ids are local to one store."""

    def __init__(self) -> None:
        self._nodes: list[Node] = []
        self._intern: dict[tuple, int] = {}

    # -- construction -------------------------------------------------
    def get(self, nid: int) -> Node:
        if not isinstance(nid, int) or nid < 0 or nid >= len(self._nodes):
            raise MIRError(f"invalid node id: {nid!r}")
        return self._nodes[nid]

    def _add(
        self, op: str, args: tuple[int, ...], value, sexp: str, size: int, depth: int
    ) -> int:
        if size > MAX_NODE_SIZE:
            raise MIRError(f"expression size {size} exceeds MAX_NODE_SIZE {MAX_NODE_SIZE}")
        key = (op, args, value)
        found = self._intern.get(key)
        if found is not None:
            return found
        nid = len(self._nodes)
        self._nodes.append(Node(nid, op, args, value, sexp, size, depth))
        self._intern[key] = nid
        return nid

    def num(self, value: Fraction | int) -> int:
        value = Fraction(value)
        if abs(value.numerator) > 10**12 or value.denominator > 10**9:
            raise MIRError("rational literal outside supported bounds")
        sexp = f"(num {value.numerator} {value.denominator})"
        return self._add("num", (), value, sexp, 1, 0)

    def var(self, name: str) -> int:
        if not isinstance(name, str) or not NAME.match(name):
            raise MIRError(f"invalid symbol name: {name!r}")
        if name in {"sqrt", "log", "exp", "sin", "cos", "neg"}:
            raise MIRError(f"reserved symbol name: {name}")
        return self._add("var", (), name, f"(var {name})", 1, 0)

    def _nary(self, op: str, args: Iterable[int]) -> int:
        flat: list[int] = []
        for a in args:
            node = self.get(a)
            if node.op == op:
                flat.extend(node.args)
            else:
                flat.append(a)
        if not flat:
            raise MIRError(f"{op} requires at least one argument")
        if len(flat) == 1:
            return flat[0]
        # Check the logical size before serializing so oversized products or
        # sums cannot allocate giant sexp strings.
        size = 1 + sum(self.get(a).size for a in flat)
        if size > MAX_NODE_SIZE:
            raise MIRError(f"expression size {size} exceeds MAX_NODE_SIZE {MAX_NODE_SIZE}")
        # sorting by the unique serialized form makes +/* content-canonical
        flat.sort(key=lambda a: self.get(a).sexp)
        # identical arguments are retained (x+x is not silently folded to 2*x)
        sexp = "(" + op + " " + " ".join(self.get(a).sexp for a in flat) + ")"
        depth = 1 + max(self.get(a).depth for a in flat)
        return self._add(op, tuple(flat), None, sexp, size, depth)

    def add(self, *args: int) -> int:
        return self._nary("add", args)

    def mul(self, *args: int) -> int:
        return self._nary("mul", args)

    def neg(self, a: int) -> int:
        node = self.get(a)
        if node.op == "num":
            return self.num(-node.value)  # type: ignore[operator]
        if node.op == "neg":
            return node.args[0]
        sexp = f"(neg {node.sexp})"
        return self._add("neg", (a,), None, sexp, 1 + node.size, 1 + node.depth)

    def sub(self, a: int, b: int) -> int:
        """a - b represented as add(a, neg(b)); neg is kept explicit."""
        return self.add(a, self.neg(b))

    def div(self, a: int, b: int) -> int:
        na, nb = self.get(a), self.get(b)
        sexp = f"(div {na.sexp} {nb.sexp})"
        return self._add(
            "div", (a, b), None, sexp, 1 + na.size + nb.size, 1 + max(na.depth, nb.depth)
        )

    def pow(self, a: int, exponent: int) -> int:
        if (
            not isinstance(exponent, int)
            or isinstance(exponent, bool)
            or not -24 <= exponent <= 24
        ):
            raise MIRError("integer exponent between -24 and 24 required")
        na = self.get(a)
        sexp = f"(pow {na.sexp} {exponent})"
        return self._add("pow", (a,), exponent, sexp, 1 + na.size, 1 + na.depth)

    def _unary(self, op: str, a: int) -> int:
        na = self.get(a)
        sexp = f"({op} {na.sexp})"
        return self._add(op, (a,), None, sexp, 1 + na.size, 1 + na.depth)

    def sqrt(self, a: int) -> int:
        return self._unary("sqrt", a)

    def log(self, a: int) -> int:
        return self._unary("log", a)

    def exp(self, a: int) -> int:
        return self._unary("exp", a)

    def sin(self, a: int) -> int:
        return self._unary("sin", a)

    def cos(self, a: int) -> int:
        return self._unary("cos", a)

    # -- inspection ---------------------------------------------------
    @property
    def node_count(self) -> int:
        return len(self._nodes)

    def nodes(self) -> tuple[Node, ...]:
        return tuple(self._nodes)

    def children(self, nid: int) -> tuple[int, ...]:
        return self.get(nid).args

    def walk(self, nid: int) -> Iterator[tuple[tuple[int, ...], int]]:
        """Preorder traversal yielding (address, node id)."""
        yield (), nid
        for i, child in enumerate(self.get(nid).args):
            for path, sub in self.walk(child):
                yield (i,) + path, sub

    def at(self, nid: int, address: tuple[int, ...]) -> int:
        cur = nid
        for step in address:
            args = self.get(cur).args
            if not isinstance(step, int) or not 0 <= step < len(args):
                raise MIRError(f"invalid address {address!r} at {cur}")
            cur = args[step]
        return cur

    def replace_at(self, nid: int, address: tuple[int, ...], replacement: int) -> int:
        self.get(replacement)
        if not address:
            return replacement
        node = self.get(nid)
        if not node.args:
            raise MIRError(f"address {address!r} passes through a leaf")
        i, rest = address[0], address[1:]
        if not 0 <= i < len(node.args):
            raise MIRError(f"invalid address component {i} for {node.op}")
        new_args = list(node.args)
        new_args[i] = self.replace_at(node.args[i], rest, replacement)
        return self._rebuild(node, new_args)

    def _rebuild(self, node: Node, args: list[int]) -> int:
        if node.op == "add":
            return self.add(*args)
        if node.op == "mul":
            return self.mul(*args)
        if node.op == "neg":
            return self.neg(args[0])
        if node.op == "div":
            return self.div(args[0], args[1])
        if node.op == "pow":
            return self.pow(args[0], int(node.value))
        if node.op in {"sqrt", "log", "exp", "sin", "cos"}:
            return self._unary(node.op, args[0])
        raise MIRError(f"cannot rebuild leaf {node.op}")

    # -- text ---------------------------------------------------------
    def render(self, nid: int) -> str:
        node = self.get(nid)
        op = node.op
        if op == "num":
            f: Fraction = node.value  # type: ignore[assignment]
            return (
                str(f.numerator)
                if f.denominator == 1
                else f"Rational({f.numerator},{f.denominator})"
            )
        if op == "var":
            return str(node.value)
        if op == "add":
            return "(" + " + ".join(self.render(a) for a in node.args) + ")"
        if op == "mul":
            return "(" + " * ".join(self.render(a) for a in node.args) + ")"
        if op == "neg":
            return f"(-{self.render(node.args[0])})"
        if op == "div":
            return f"({self.render(node.args[0])} / {self.render(node.args[1])})"
        if op == "pow":
            base = self.render(node.args[0])
            if base.startswith("-"):
                base = f"({base})"
            return f"({base} ** {node.value})"
        return f"{op}({self.render(node.args[0])})"

    def parse_sexp(self, text: str) -> int:
        return _parse_sexp(self, text, limit=4096)

    def variables(self, nid: int) -> frozenset[str]:
        out: set[str] = set()
        for _, sub in self.walk(nid):
            node = self.get(sub)
            if node.op == "var":
                out.add(str(node.value))
        return frozenset(out)


def _parse_sexp(store: Store, text: str, limit: int = 4096) -> int:
    if not isinstance(text, str) or len(text) > limit or "\n" in text or "\x00" in text:
        raise MIRError("invalid sexp text")
    pos = 0
    n = len(text)

    def skip() -> None:
        nonlocal pos
        while pos < n and text[pos] == " ":
            pos += 1

    def token() -> str:
        nonlocal pos
        skip()
        start = pos
        while pos < n and text[pos] not in " ()":
            pos += 1
        if start == pos:
            raise MIRError(f"expected token at {pos}")
        return text[start:pos]

    def expr() -> int:
        nonlocal pos
        skip()
        if pos >= n or text[pos] != "(":
            raise MIRError(f"expected '(' at {pos}")
        pos += 1
        op = token()
        if op == "num":
            p = int(token())
            q = int(token())
            if q <= 0:
                raise MIRError("non-positive denominator")
            out = store.num(Fraction(p, q))
        elif op == "var":
            out = store.var(token())
        elif op == "add" or op == "mul":
            args: list[int] = []
            skip()
            while pos < n and text[pos] != ")":
                args.append(expr())
                skip()
            if not args:
                raise MIRError(f"empty {op}")
            out = store.add(*args) if op == "add" else store.mul(*args)
        elif op == "pow":
            base = expr()
            e = token()
            if not e.lstrip("-").isdigit():
                raise MIRError("non-integer exponent")
            out = store.pow(base, int(e))
        elif op in {"neg", "sqrt", "log", "exp", "sin", "cos"}:
            out = getattr(store, op)(expr())
        elif op == "div":
            out = store.div(expr(), expr())
        else:
            raise MIRError(f"unsupported operator {op!r}")
        skip()
        if pos >= n or text[pos] != ")":
            raise MIRError(f"expected ')' at {pos}")
        pos += 1
        return out

    result = expr()
    skip()
    if pos != n:
        raise MIRError("trailing characters in sexp")
    return result


class Parser:
    """Strict parser for arithmetic, functions, integers, Rational(p,q) and symbols."""

    TOKEN = __import__("re").compile(
        r"\s*(?:(Rational\(-?\d+,\d+\)|\d+)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*)|([+\-*/()]))"
    )

    def __init__(self, store: Store, text: str) -> None:
        if (
            not isinstance(text, str)
            or len(text) > MAX_SOURCE
            or "\n" in text
            or "\r" in text
            or "\x00" in text
        ):
            raise MIRError("invalid source text")
        self.store = store
        self.tokens: list[str] = []
        pos = 0
        while pos < len(text):
            m = self.TOKEN.match(text, pos)
            if not m:
                raise MIRError(f"invalid character at {pos}")
            tok = m.group(1) or m.group(2) or m.group(3) or m.group(4)
            self.tokens.append(tok)
            pos = m.end()
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, want: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (want is not None and tok != want):
            raise MIRError(f"expected {want!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse(self) -> int:
        if not self.tokens:
            raise MIRError("empty expression")
        out = self.additive()
        if self.peek() is not None:
            raise MIRError(f"unexpected token {self.peek()!r}")
        return out

    def additive(self) -> int:
        terms = [self.multiplicative()]
        while self.peek() in {"+", "-"}:
            op = self.take()
            rhs = self.multiplicative()
            terms.append(rhs if op == "+" else self.store.neg(rhs))
        return self.store.add(*terms) if len(terms) > 1 else terms[0]

    def multiplicative(self) -> int:
        factors = [self.unary()]
        while self.peek() in {"*", "/"}:
            op = self.take()
            rhs = self.unary()
            factors.append(rhs if op == "*" else self.store.div(factors.pop(), rhs))
        return self.store.mul(*factors) if len(factors) > 1 else factors[0]

    def unary(self) -> int:
        tok = self.peek()
        if tok == "-":
            self.take()
            return self.store.neg(self.unary())
        if tok == "+":
            self.take()
            return self.unary()
        return self.power()

    def power(self) -> int:
        base = self.atom()
        if self.peek() == "**":
            self.take()
            sign = 1
            if self.peek() == "(":
                self.take("(")
                if self.peek() in {"+", "-"}:
                    sign = -1 if self.take() == "-" else 1
                exp = self.integer()
                self.take(")")
                return self.store.pow(base, sign * exp)
            if self.peek() == "-":
                self.take()
                exp = self.integer()
                return self.store.pow(base, -exp)
            if self.peek() == "+":
                self.take()
            return self.store.pow(base, self.integer())
        return base

    def integer(self) -> int:
        tok = self.take()
        if not tok.isdigit():
            raise MIRError(f"expected integer, got {tok!r}")
        return int(tok)

    def atom(self) -> int:
        tok = self.peek()
        if tok is None:
            raise MIRError("unexpected end of expression")
        if tok.startswith("Rational("):
            # Keep a folded coefficient distinct from an unevaluated division.
            # Plain p/q must still be a division in the frozen search grammar.
            self.take()
            num, den = tok[9:-1].split(",")
            if int(den) == 0:
                raise MIRError("zero rational denominator")
            return self.store.num(Fraction(int(num), int(den)))
        if tok.isdigit():
            self.take()
            return self.store.num(int(tok))
        if tok == "(":
            self.take("(")
            inner = self.additive()
            self.take(")")
            return inner
        if tok in {"sqrt", "log", "exp", "sin", "cos"}:
            fn = self.take()
            self.take("(")
            arg = self.additive()
            self.take(")")
            return getattr(self.store, fn)(arg)
        if tok[0].isalpha() or tok[0] == "_":
            self.take()
            if tok in {"neg"}:
                raise MIRError("reserved word")
            return self.store.var(tok)
        raise MIRError(f"unexpected token {tok!r}")


def parse(store: Store, text: str) -> int:
    return Parser(store, text).parse()
