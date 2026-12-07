import json
import math
from pathlib import Path
import random
import sys
import unicodedata

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import RAW_PATH


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def maybe_unaccent(text: str, prob: float = 0.25) -> str:
    return strip_accents(text) if random.random() < prob else text


def fmt_num(val: float) -> str:
    if abs(val) < 1e-11:
        val = 0.0
    if abs(val - round(val)) < 1e-7 and abs(val) < 1e15:
        return str(int(round(val)))
    return f"{val:.10g}"


class Fx590Spec:
    """Doc dac ta tu data/config/fx590_spec.json (Single Source of Truth)."""

    def __init__(self, spec_path: Path = Path("data/config/fx590_spec.json")):
        with open(spec_path, "r", encoding="utf-8") as f:
            self.raw = json.load(f)

        tags = self.raw["tags"]
        self.calc_open = tags["calc_open"]
        self.calc_close = tags["calc_close"]
        self.result_open = tags["result_open"]
        self.result_close = tags["result_close"]

        self.ops = {op: op for op in self.raw["operators"]}
        self.const_info = {c["symbol"].lower(): c for c in self.raw["constants"]}
        self.func_info = {fn["name"].lower(): fn for fn in self.raw["functions"]}
        self.mode_info = {m["name"].lower(): m for m in self.raw["modes"]}

    def op(self, symbol: str) -> str:
        return self.ops[symbol]

    def const(self, symbol: str) -> str:
        return self.const_info[symbol.lower()]["symbol"]

    def fn(self, name: str) -> str:
        return self.func_info[name.lower()]["name"]

    def mode(self, name: str) -> str:
        return self.mode_info[name.lower()]["name"]

    def call_fn(self, name: str, *args: str) -> str:
        return f"{self.fn(name)}{self.op('(')}{', '.join(args)}{self.op(')')}"

    def call_mode(self, name: str, *args: str) -> str:
        return f"{self.mode(name)}{self.op('(')}{', '.join(args)}{self.op(')')}"

    def wrap_calc(self, expr: str, result: str) -> str:
        return f"{self.calc_open} {expr} {self.calc_close}{self.result_open} {result} {self.result_close}"


def build_stage1_extract(rng: random.Random, sp: Fx590Spec, n: int) -> list[dict]:
    """Tang 1: Luyen mach tri nho & trich xuat bien so (Grounding), KHONG dung may tinh."""
    topics = []
    mul, div, add, sub, pwr, lp, rp = (
        sp.op("*"), sp.op("/"), sp.op("+"), sp.op("-"), sp.op("^"), sp.op("("), sp.op(")")
    )

    # E1. Trich xuat tham so hinh chu nhat (bao gom dang 12 x 15, dai a rong b)
    s_rect_ext = []
    for _ in range(n):
        a, b = rng.randint(1, 150), rng.randint(1, 150)
        q = rng.choice([
            f"Tính diện tích hình chữ nhật {a} x {b}",
            f"Tính diện tích hình chữ nhật {a}x{b}",
            f"Tính chu vi hình chữ nhật {a} x {b}",
            f"Hình chữ nhật có chiều dài {a}, chiều rộng {b}",
            f"Hình chữ nhật có chiều dài chiều rộng là {a}, {b}",
            f"Cho hình chữ nhật dài {a} cm rộng {b} cm",
        ])
        ans = f"Tham số trích xuất: chiều dài a = {a}, chiều rộng b = {b}."
        s_rect_ext.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Diện tích hình chữ nhật chiều dài a, chiều rộng b: S = a {mul} b.",
        "samples": s_rect_ext,
    })

    # E2. Trich xuat 2 so cho UCLN
    s_gcd_ext = []
    for _ in range(n):
        a, b = rng.randint(2, 100), rng.randint(2, 100)
        q = rng.choice([
            f"Ước chung lớn nhất của {a} và {b} là mấy?",
            f"Tìm ƯCLN của {a} và {b}",
        ])
        ans = f"Tham số trích xuất: số thứ nhất a = {a}, số thứ hai b = {b}."
        s_gcd_ext.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Ước chung lớn nhất của hai số nguyên a và b: dùng hàm {sp.func_info['gcd']['syntax']}.",
        "samples": s_gcd_ext,
    })

    # E3. Trich xuat 2 so cho BCNN
    s_lcm_ext = []
    for _ in range(n):
        a, b = rng.randint(2, 100), rng.randint(2, 100)
        q = rng.choice([
            f"Bội chung nhỏ nhất của {a} và {b} là bao nhiêu?",
            f"Tìm BCNN của hai số {a}, {b}",
        ])
        ans = f"Tham số trích xuất: số thứ nhất a = {a}, số thứ hai b = {b}."
        s_lcm_ext.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Bội chung nhỏ nhất của hai số nguyên a và b: dùng hàm {sp.func_info['lcm']['syntax']}.",
        "samples": s_lcm_ext,
    })

    # E4. Trich xuat tham so hinh thang
    s_trap_ext = []
    for _ in range(n):
        a, b, h = rng.randint(1, 80), rng.randint(1, 80), rng.randint(1, 50)
        q = rng.choice([
            f"Tính diện tích hình thang có đáy lớn {a}, đáy nhỏ {b}, chiều cao {h}",
            f"Tính diện tích hình thang có 2 cạnh đáy là {a}, {b} chiều dài là {h}",
        ])
        ans = f"Tham số trích xuất: đáy lớn a = {a}, đáy nhỏ b = {b}, chiều cao h = {h}."
        s_trap_ext.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Diện tích hình thang có hai đáy a, b và chiều cao h: S = {lp}a {add} b{rp} {mul} h {div} 2.",
        "samples": s_trap_ext,
    })

    # E5. Trich xuat tham so hinh hop chu nhat
    s_box_ext = []
    for _ in range(n):
        a, b, c = rng.randint(1, 80), rng.randint(1, 80), rng.randint(1, 50)
        q = rng.choice([
            f"Tính thể tích hình hộp có 3 cạnh {a} {b} {c}",
            f"Tính thể tích hình hộp chữ nhật dài {a}, rộng {b}, cao {c}",
        ])
        ans = f"Tham số trích xuất: a = {a}, b = {b}, c = {c}."
        s_box_ext.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Thể tích hình hộp chữ nhật ba kích thước a, b, c: V = a {mul} b {mul} c.",
        "samples": s_box_ext,
    })

    # E6. Tra loi ly thuyet cong thuc thuan tuy (khong goi may tinh), moi context chi 1 cong thuc
    theory_topics = [
        {
            "context": f"Diện tích hình vuông cạnh a: S = a{pwr}2.",
            "qas": [
                ("Công thức tính diện tích hình vuông là gì?", f"Diện tích hình vuông cạnh a là S = a{pwr}2."),
            ],
        },
        {
            "context": f"Chu vi hình vuông cạnh a: P = 4 {mul} a.",
            "qas": [
                ("Công thức tính chu vi hình vuông là gì?", f"Chu vi hình vuông cạnh a là P = 4 {mul} a."),
            ],
        },
        {
            "context": f"Diện tích hình chữ nhật chiều dài a, chiều rộng b: S = a {mul} b.",
            "qas": [
                ("Công thức tính diện tích hình chữ nhật là gì?", f"Diện tích hình chữ nhật chiều dài a, chiều rộng b là S = a {mul} b."),
            ],
        },
        {
            "context": f"Chu vi hình chữ nhật chiều dài a, chiều rộng b: P = {lp}a {add} b{rp} {mul} 2.",
            "qas": [
                ("Công thức tính chu vi hình chữ nhật là gì?", f"Chu vi hình chữ nhật chiều dài a, chiều rộng b là P = {lp}a {add} b{rp} {mul} 2."),
            ],
        },
        {
            "context": f"Diện tích hình thang có hai đáy a, b và chiều cao h: S = {lp}a {add} b{rp} {mul} h {div} 2.",
            "qas": [
                ("Công thức tính diện tích hình thang là gì?", f"Diện tích hình thang hai đáy a, b và chiều cao h là S = {lp}a {add} b{rp} {mul} h {div} 2."),
            ],
        },
        {
            "context": f"Thể tích hình hộp chữ nhật ba kích thước a, b, c: V = a {mul} b {mul} c.",
            "qas": [
                ("Công thức thể tích hình hộp chữ nhật là gì?", f"Thể tích hình hộp chữ nhật ba kích thước a, b, c là V = a {mul} b {mul} c."),
            ],
        },
        {
            "context": f"Định lý Pytago trong tam giác vuông: c{pwr}2 = a{pwr}2 {add} b{pwr}2.",
            "qas": [
                ("Phát biểu định lý Pytago trong tam giác vuông", f"Trong tam giác vuông cạnh huyền c và hai cạnh góc vuông a, b: c{pwr}2 = a{pwr}2 {add} b{pwr}2."),
            ],
        },
    ]

    for topic in theory_topics:
        theory_samples = []
        for _ in range(max(1, n // 2)):
            qt, at = rng.choice(topic["qas"])
            theory_samples.append({"user": maybe_unaccent(qt), "assistant": at})
        topics.append({
            "context": topic["context"],
            "samples": theory_samples,
        })

    return topics


def build_stage2_calc(rng: random.Random, sp: Fx590Spec, n: int) -> list[dict]:
    """Tang 2: Luyen dung may tinh fx-590 (1 context = 1 ham/lenh duy nhat, co Grounding)."""
    topics = []
    add, sub, mul, div, pwr, mod, bang, lp, rp = (
        sp.op("+"), sp.op("-"), sp.op("*"), sp.op("/"),
        sp.op("^"), sp.op("%"), sp.op("!"), sp.op("("), sp.op(")")
    )

    # C1. So hoc co ban (+, -, *, /, %, ngoac)
    s_arith = []
    for _ in range(n * 2):
        kind = rng.choice(["add", "sub", "mul", "mul3", "div", "mod", "paren"])
        if kind == "add":
            a, b = rng.randint(1, 200), rng.randint(1, 200)
            expr, res = f"{a} {add} {b}", str(a + b)
            q = rng.choice([f"{a} cộng {b} bằng mấy", f"Tính {a} {add} {b}", f"{a} + {b} bằng bao nhiêu"])
        elif kind == "sub":
            a = rng.randint(5, 250)
            b = rng.randint(1, a)
            expr, res = f"{a} {sub} {b}", str(a - b)
            q = rng.choice([f"{a} trừ {b} bằng mấy", f"Tính {a} {sub} {b}"])
        elif kind == "mul":
            a, b = rng.randint(1, 60), rng.randint(1, 60)
            expr, res = f"{a} {mul} {b}", str(a * b)
            q = rng.choice([f"{a} nhân {b} bằng mấy", f"Tính {a} {mul} {b}", f"Tính {a} x {b}"])
        elif kind == "mul3":
            a, b, c = rng.randint(1, 15), rng.randint(1, 15), rng.randint(1, 15)
            expr, res = f"{a} {mul} {b} {mul} {c}", str(a * b * c)
            q = rng.choice([f"Tính {a} {mul} {b} {mul} {c}", f"Tích của {a}, {b} và {c}"])
        elif kind == "div":
            b = rng.randint(2, 25)
            r_val = rng.randint(1, 40)
            a = b * r_val
            expr, res = f"{a} {div} {b}", str(r_val)
            q = rng.choice([f"{a} chia {b} bằng mấy", f"Tính {a} {div} {b}"])
        elif kind == "mod":
            a, b = rng.randint(10, 150), rng.randint(3, 19)
            expr, res = f"{a} {mod} {b}", str(a % b)
            q = f"Tính {a} {mod} {b}"
        else:
            a, b, c = rng.randint(1, 30), rng.randint(1, 30), rng.randint(2, 12)
            expr, res = f"{lp}{a} {add} {b}{rp} {mul} {c}", str((a + b) * c)
            q = f"Tính giá trị biểu thức {lp}{a} {add} {b}{rp} {mul} {c}"
        ans = f"Biểu thức cần tính là {expr}:\n{sp.wrap_calc(expr, res)}Kết quả bằng {res}."
        s_arith.append({"user": maybe_unaccent(q), "assistant": ans})

    # Tang cuong phep tinh 2 so don gian de on dinh hanh vi <|calc|>
    for _ in range(n * 2):
        kind = rng.choice(["add", "sub", "mul", "div"])
        if kind == "add":
            a, b = rng.randint(1, 300), rng.randint(1, 300)
            expr, res = f"{a} {add} {b}", str(a + b)
            q = rng.choice([
                f"Tính {a} + {b}",
                f"Phép cộng {a} và {b} bằng bao nhiêu",
                f"Cho mình biết {a} cộng {b} bằng mấy",
            ])
        elif kind == "sub":
            a = rng.randint(20, 400)
            b = rng.randint(1, a)
            expr, res = f"{a} {sub} {b}", str(a - b)
            q = rng.choice([
                f"Tính {a} - {b}",
                f"Phép trừ {a} và {b} bằng bao nhiêu",
                f"{a} trừ đi {b} còn mấy",
            ])
        elif kind == "mul":
            a, b = rng.randint(1, 120), rng.randint(1, 120)
            expr, res = f"{a} {mul} {b}", str(a * b)
            q = rng.choice([
                f"Tính {a} * {b}",
                f"Phép nhân {a} với {b} bằng bao nhiêu",
                f"{a} nhân với {b} bằng mấy",
            ])
        else:
            b = rng.randint(2, 50)
            r_val = rng.randint(1, 80)
            a = b * r_val
            expr, res = f"{a} {div} {b}", str(r_val)
            q = rng.choice([
                f"Tính {a} / {b}",
                f"Phép chia {a} cho {b} bằng bao nhiêu",
                f"{a} chia cho {b} bằng mấy",
            ])
        ans = f"Biểu thức cần tính là {expr}:\n{sp.wrap_calc(expr, res)}Kết quả bằng {res}."
        s_arith.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Phép tính số học cơ bản cộng trừ nhân chia bằng mấy bao nhiêu: cộng ({add}), trừ ({sub}), nhân ({mul}), chia ({div}), chia dư ({mod}) và dấu ngoặc {lp}{rp}.",
        "samples": s_arith,
    })

    # C2. Hang so pi va e (tach rieng)
    pi_sym, e_sym = sp.const("pi"), sp.const("e")
    pi_val, e_val = fmt_num(math.pi), fmt_num(math.e)
    s_const = []
    for _ in range(n // 2):
        if rng.random() < 0.6:
            q = rng.choice([f"Số {pi_sym} có giá trị mấy", f"Giá trị của {pi_sym} bằng bao nhiêu"])
            ans = f"Hằng số {pi_sym}:\n{sp.wrap_calc(pi_sym, pi_val)}Giá trị xấp xỉ của {pi_sym} là {pi_val}."
        else:
            q = rng.choice([f"Hằng số {e_sym} bằng mấy", f"Giá trị của {e_sym} là bao nhiêu"])
            ans = f"Hằng số {e_sym}:\n{sp.wrap_calc(e_sym, e_val)}Giá trị xấp xỉ của {e_sym} là {e_val}."
        s_const.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Hằng số toán học: số pi ký hiệu {pi_sym}, hằng số Euler ký hiệu {e_sym}.",
        "samples": s_const,
    })

    # C3. Tach rieng UCLN (gcd) va BCNN (lcm) thanh 2 topic doc lap!
    s_gcd = []
    for _ in range(n):
        a, b = rng.randint(2, 80), rng.randint(2, 80)
        expr = sp.call_fn("gcd", str(a), str(b))
        res = str(math.gcd(a, b))
        q = rng.choice([
            f"Ước chung lớn nhất của {a} và {b} là mấy",
            f"Tìm ước chung lớn nhất của {a} và {b}",
            f"ƯCLN của {a} và {b} bằng bao nhiêu",
        ])
        ans = f"Với a = {a}, b = {b}, dùng hàm {sp.func_info['gcd']['syntax']}:\n{sp.wrap_calc(expr, res)}Ước chung lớn nhất là {res}."
        s_gcd.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Ước chung lớn nhất (ƯCLN) của hai số a và b: dùng hàm {sp.func_info['gcd']['syntax']}.",
        "samples": s_gcd,
    })

    s_lcm = []
    for _ in range(n):
        a, b = rng.randint(2, 50), rng.randint(2, 50)
        expr = sp.call_fn("lcm", str(a), str(b))
        res = str(math.lcm(a, b))
        q = rng.choice([
            f"Bội chung nhỏ nhất của {a} và {b} là mấy",
            f"Tìm bội chung nhỏ nhất của {a} và {b}",
            f"BCNN của {a} và {b} bằng bao nhiêu",
        ])
        ans = f"Với a = {a}, b = {b}, dùng hàm {sp.func_info['lcm']['syntax']}:\n{sp.wrap_calc(expr, res)}Bội chung nhỏ nhất là {res}."
        s_lcm.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Bội chung nhỏ nhất (BCNN) của hai số a và b: dùng hàm {sp.func_info['lcm']['syntax']}.",
        "samples": s_lcm,
    })

    # C4. Can bac hai (sqrt) va Luy thua (^)
    s_sqrt = []
    for _ in range(n):
        k = rng.randint(1, 35)
        num = k * k
        expr = sp.call_fn("sqrt", str(num))
        q = rng.choice([f"Tính căn bậc hai của {num}", f"Căn bậc 2 của {num} bằng mấy"])
        ans = f"Với x = {num}, dùng hàm {sp.func_info['sqrt']['syntax']}:\n{sp.wrap_calc(expr, str(k))}Căn bậc hai của {num} là {k}."
        s_sqrt.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Căn bậc hai của số x không âm: dùng hàm {sp.func_info['sqrt']['syntax']}.",
        "samples": s_sqrt,
    })

    # C5. Phan tich thua so nguyen to (fact) va Rut gon phan so (frac) - tach rieng
    def py_factorize(num: int) -> str:
        parts = []
        d, temp = 2, num
        while d * d <= temp:
            exp = 0
            while temp % d == 0:
                temp //= d
                exp += 1
            if exp == 1:
                parts.append(str(d))
            elif exp > 1:
                parts.append(f"{d}{pwr}{exp}")
            d += 1
        if temp > 1:
            parts.append(str(temp))
        return f" {mul} ".join(parts)

    s_fact = []
    for _ in range(n):
        num = rng.randint(12, 500)
        expr = sp.call_mode("fact", str(num))
        res = py_factorize(num)
        q = f"Phân tích số {num} ra thừa số nguyên tố"
        ans = f"Với n = {num}, dùng lệnh {sp.mode_info['fact']['syntax']}:\n{sp.wrap_calc(expr, res)}Kết quả: {num} = {res}."
        s_fact.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Phân tích số nguyên n ra thừa số nguyên tố: dùng lệnh {sp.mode_info['fact']['syntax']}.",
        "samples": s_fact,
    })

    s_frac = []
    for _ in range(n):
        g = rng.randint(2, 15)
        p, q_den = rng.randint(1, 20), rng.randint(2, 20)
        while math.gcd(p, q_den) != 1:
            q_den = rng.randint(2, 20)
        num, den = p * g, q_den * g
        expr = sp.call_mode("frac", str(num), str(den))
        res = str(p) if q_den == 1 else f"{p}{div}{q_den}"
        q = f"Rút gọn phân số {num}/{den}"
        ans = f"Với tử số a = {num}, mẫu số b = {den}, dùng lệnh {sp.mode_info['frac']['syntax']}:\n{sp.wrap_calc(expr, res)}Phân số tối giản là {res}."
        s_frac.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Rút gọn phân số a/b về tối giản: dùng lệnh {sp.mode_info['frac']['syntax']}.",
        "samples": s_frac,
    })

    # C6. Giai phuong trinh bac 1 (solve1), bac 2 (solve2), he 2 an (sys2) - tach rieng
    s_s1 = []
    for _ in range(n):
        a = rng.randint(2, 20)
        x = rng.randint(-15, 15)
        b = -a * x
        sb = f"{add} {b}" if b >= 0 else f"{sub} {abs(b)}"
        expr = sp.call_mode("solve1", str(a), str(b))
        res = f"x = {x}"
        q = f"Giải phương trình bậc nhất {a}x {sb} = 0"
        ans = f"Với a = {a}, b = {b}, dùng chế độ {sp.mode_info['solve1']['syntax']}:\n{sp.wrap_calc(expr, res)}Nghiệm là {res}."
        s_s1.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Giải phương trình bậc nhất ax + b = 0: dùng chế độ {sp.mode_info['solve1']['syntax']}.",
        "samples": s_s1,
    })

    s_s2 = []
    for _ in range(n):
        x1, x2 = rng.randint(-9, 9), rng.randint(-9, 9)
        a, b, c = 1, -(x1 + x2), x1 * x2
        sb = f"{add} {b}x" if b >= 0 else f"{sub} {abs(b)}x"
        sc = f"{add} {c}" if c >= 0 else f"{sub} {abs(c)}"
        expr = sp.call_mode("solve2", str(a), str(b), str(c))
        res = f"x = {x1}" if x1 == x2 else f"x1 = {min(x1, x2)}; x2 = {max(x1, x2)}"
        q = f"Giải phương trình bậc hai x{pwr}2 {sb} {sc} = 0"
        ans = f"Với a = {a}, b = {b}, c = {c}, dùng chế độ {sp.mode_info['solve2']['syntax']}:\n{sp.wrap_calc(expr, res)}Kết quả: {res}."
        s_s2.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Giải phương trình bậc hai ax^2 + bx + c = 0: dùng chế độ {sp.mode_info['solve2']['syntax']}.",
        "samples": s_s2,
    })

    return topics


def build_stage3_solve(rng: random.Random, sp: Fx590Spec, n: int) -> list[dict]:
    """Tang 3: Giai bai tap Cap 1 - Cap 2 hoan chinh (1 context = 1 cong thuc + Grounding)."""
    topics = []
    add, sub, mul, div, pwr, lp, rp = (
        sp.op("+"), sp.op("-"), sp.op("*"), sp.op("/"), sp.op("^"), sp.op("("), sp.op(")")
    )
    pi_sym = sp.const("pi")

    # M1. Tong 1 den n
    s_sum = []
    for _ in range(n):
        num = rng.randint(2, 400)
        expr = f"{num} {mul} {lp}{num} {add} 1{rp} {div} 2"
        res = str(num * (num + 1) // 2)
        q = rng.choice([
            f"Tính tổng từ 1 đến {num}",
            f"Tính tổng các số tự nhiên từ 1 đến {num}",
            f"Cộng liên tiếp từ 1 tới {num} được kết quả bằng mấy?",
        ])
        ans = f"Với n = {num}, áp dụng công thức S = n {mul} {lp}n {add} 1{rp} {div} 2:\n{sp.wrap_calc(expr, res)}Tổng từ 1 đến {num} là {res}."
        s_sum.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Công thức tính tổng n số tự nhiên liên tiếp từ 1 đến n: S = n {mul} {lp}n {add} 1{rp} {div} 2.",
        "samples": s_sum,
    })

    # M2. Tach rieng Dien tich hinh chu nhat (bao gom dang 12 x 15)
    s_rect_area = []
    for _ in range(n):
        a, b = rng.randint(1, 120), rng.randint(1, 120)
        expr = f"{a} {mul} {b}"
        res = str(a * b)
        q = rng.choice([
            f"Tính diện tích hình chữ nhật {a} x {b}",
            f"Tính diện tích hình chữ nhật {a}x{b}",
            f"Tính diện tích hình chữ nhật chiều dài {a}, chiều rộng {b}",
            f"Hình chữ nhật có chiều dài chiều rộng là {a}, {b} thì diện tích là bao nhiêu?",
            f"Hình chữ nhật dài {a} cm rộng {b} cm có diện tích bằng bao nhiêu?",
        ])
        ans = f"Với chiều dài a = {a}, chiều rộng b = {b}, diện tích hình chữ nhật là:\n{sp.wrap_calc(expr, res)}Diện tích hình chữ nhật bằng {res}."
        s_rect_area.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Diện tích hình chữ nhật chiều dài a, chiều rộng b: S = a {mul} b.",
        "samples": s_rect_area,
    })

    # M3. Tach rieng Chu vi hinh chu nhat (bao gom dang 10 x 15)
    s_rect_peri = []
    for _ in range(n):
        a, b = rng.randint(1, 120), rng.randint(1, 120)
        expr = f"{lp}{a} {add} {b}{rp} {mul} 2"
        res = str((a + b) * 2)
        q = rng.choice([
            f"Tính chu vi hình chữ nhật {a} x {b}",
            f"Tính chu vi hình chữ nhật {a}x{b}",
            f"Tính chu vi hình chữ nhật chiều dài {a}, chiều rộng {b}",
            f"Hình chữ nhật có chiều dài chiều rộng là {a}, {b} thì chu vi là bao nhiêu?",
            f"Hình chữ nhật dài {a} m rộng {b} m có chu vi là mấy?",
        ])
        ans = f"Với chiều dài a = {a}, chiều rộng b = {b}, chu vi hình chữ nhật là:\n{sp.wrap_calc(expr, res)}Chu vi hình chữ nhật bằng {res}."
        s_rect_peri.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Chu vi hình chữ nhật chiều dài a, chiều rộng b: P = {lp}a {add} b{rp} {mul} 2.",
        "samples": s_rect_peri,
    })

    # M4. Tach rieng Dien tich & Chu vi hinh vuong
    s_sq = []
    for _ in range(n):
        a = rng.randint(1, 100)
        expr, res = f"{a} {mul} {a}", str(a * a)
        q = rng.choice([f"Tính diện tích hình vuông cạnh {a}", f"Hình vuông cạnh {a} cm có diện tích bằng mấy?"])
        ans = f"Với cạnh a = {a}, diện tích hình vuông là:\n{sp.wrap_calc(expr, res)}Diện tích hình vuông bằng {res}."
        s_sq.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Diện tích hình vuông cạnh a: S = a {mul} a = a{pwr}2.",
        "samples": s_sq,
    })

    # M5. Dien tich hinh thang
    s_trap = []
    for _ in range(n):
        a, b, h = rng.randint(1, 70), rng.randint(1, 70), rng.randint(1, 50)
        expr = f"{lp}{a} {add} {b}{rp} {mul} {h} {div} 2"
        res = fmt_num((a + b) * h / 2.0)
        q = rng.choice([
            f"Tính diện tích hình thang có đáy lớn {a}, đáy nhỏ {b} và chiều cao {h}",
            f"Tính diện tích hình thang có 2 cạnh đáy là {a}, {b} chiều dài là {h}",
        ])
        ans = f"Với đáy lớn a = {a}, đáy nhỏ b = {b}, chiều cao h = {h}, diện tích hình thang là:\n{sp.wrap_calc(expr, res)}Diện tích hình thang bằng {res}."
        s_trap.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Diện tích hình thang có hai đáy a, b và chiều cao h: S = {lp}a {add} b{rp} {mul} h {div} 2.",
        "samples": s_trap,
    })

    # M6. Chu vi & Dien tich hinh tron (tach rieng 2 topic)
    s_circ_c = []
    for _ in range(n):
        r = rng.randint(1, 40)
        expr = f"2 {mul} {pi_sym} {mul} {r}"
        res = fmt_num(2.0 * math.pi * r)
        q = f"Tính chu vi hình tròn có bán kính r = {r}"
        ans = f"Với bán kính r = {r}, chu vi hình tròn là:\n{sp.wrap_calc(expr, res)}Chu vi hình tròn bằng {res}."
        s_circ_c.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Chu vi hình tròn bán kính r: C = 2 {mul} {pi_sym} {mul} r.",
        "samples": s_circ_c,
    })

    s_circ_s = []
    for _ in range(n):
        r = rng.randint(1, 40)
        expr = f"{pi_sym} {mul} {r}{pwr}2"
        res = fmt_num(math.pi * r * r)
        q = f"Tính diện tích hình tròn bán kính {r}"
        ans = f"Với bán kính r = {r}, diện tích hình tròn là:\n{sp.wrap_calc(expr, res)}Diện tích hình tròn bằng {res}."
        s_circ_s.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Diện tích hình tròn bán kính r: S = {pi_sym} {mul} r{pwr}2.",
        "samples": s_circ_s,
    })

    # M7. Dinh ly Pytago
    s_pytago = []
    triples = [(3, 4, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17), (7, 24, 25), (9, 12, 15)]
    for _ in range(n):
        k = rng.randint(1, 5)
        a0, b0, c0 = rng.choice(triples)
        a, b, c = a0 * k, b0 * k, c0 * k
        expr = sp.call_fn("sqrt", f"{a}{pwr}2 {add} {b}{pwr}2")
        q = f"Tam giác vuông có hai cạnh góc vuông {a} và {b}. Tính cạnh huyền."
        ans = f"Với hai cạnh góc vuông a = {a}, b = {b}, cạnh huyền là:\n{sp.wrap_calc(expr, str(c))}Độ dài cạnh huyền là {c}."
        s_pytago.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Định lý Pytago trong tam giác vuông hai cạnh góc vuông a, b và cạnh huyền c: c = {sp.call_fn('sqrt', f'a{pwr}2 {add} b{pwr}2')}.",
        "samples": s_pytago,
    })

    # M8. The tich hinh hop chu nhat
    s_vol = []
    for _ in range(n):
        a, b, c = rng.randint(1, 30), rng.randint(1, 25), rng.randint(1, 20)
        expr = f"{a} {mul} {b} {mul} {c}"
        res = str(a * b * c)
        q = rng.choice([
            f"Tính thể tích hình hộp có 3 cạnh {a} {b} {c}",
            f"Tính thể tích hình hộp chữ nhật chiều dài {a}, chiều rộng {b}, chiều cao {c}",
        ])
        ans = f"Với a = {a}, b = {b}, c = {c}, thể tích hình hộp chữ nhật là:\n{sp.wrap_calc(expr, res)}Thể tích hình hộp bằng {res}."
        s_vol.append({"user": maybe_unaccent(q), "assistant": ans})
    topics.append({
        "context": f"Thể tích hình hộp chữ nhật kích thước a, b, c: V = a {mul} b {mul} c.",
        "samples": s_vol,
    })

    return topics


def add_negative_samples(topics: list[dict], rng: random.Random) -> None:
    unrelated_questions = [
        "Thủ đô của nước Pháp là thành phố nào?",
        "Nguyên tử khối của nguyên tố Sắt (Fe) bằng bao nhiêu?",
        "Ai là tác giả của tác phẩm Truyện Kiều?",
        "Nước sôi ở nhiệt độ bao nhiêu độ C?",
        "Vận tốc ánh sáng trong chân không là bao nhiêu?",
    ]
    for topic in topics:
        n_neg = max(6, len(topic["samples"]) // 12)
        for _ in range(n_neg):
            topic["samples"].append({
                "user": maybe_unaccent(rng.choice(unrelated_questions)),
                "assistant": "Thông tin này không có trong tài liệu được cung cấp.",
            })


def build_math_dataset(stage: str = "all", samples_per_topic: int = 500) -> list[dict]:
    """
    Lo trinh 3 tang tu data/config/fx590_spec.json:
    - 'extract': Tang 1 - Trich xuat bien so & hoc ly thuyet (khong goi may tinh)
    - 'calc'   : Tang 2 - Thuan thuc may tinh fx-590 (1 context = 1 lenh)
    - 'solve'  : Tang 3 - Giai bai tap Cap 1 - Cap 2 hoan chinh
    - 'final'  : Tang 3 cuoi chi gom calc + solve (khong gom extract)
    - 'all'    : Gop ca 3 tang (chi de train tokenizer)
    """
    rng = random.Random(42)
    sp = Fx590Spec()

    topics: list[dict] = []
    if stage in ("extract", "all"):
        topics.extend(build_stage1_extract(rng, sp, samples_per_topic))
    if stage in ("calc", "all", "final"):
        topics.extend(build_stage2_calc(rng, sp, samples_per_topic))
    if stage in ("solve", "all", "final"):
        topics.extend(build_stage3_solve(rng, sp, samples_per_topic))

    add_negative_samples(topics, rng)
    return topics


def generate_sample_raw(
    out_file: Path = RAW_PATH / "math.json",
    stage: str = "all",
    samples_per_topic: int = 500,
) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    topics = build_math_dataset(stage=stage, samples_per_topic=samples_per_topic)
    total_samples = sum(len(t["samples"]) for t in topics)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(topics, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Stage='{stage}' | Da sinh {len(topics)} chu de ({total_samples} mau SFT) tai {out_file}")


if __name__ == "__main__":
    target_stage = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
    generate_sample_raw(stage=target_stage, samples_per_topic=500)