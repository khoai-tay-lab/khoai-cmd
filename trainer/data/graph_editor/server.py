from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import unicodedata
from urllib.parse import parse_qs, urlparse

from trainer.config import DATA_PATH

KG_DIR = DATA_PATH / "raw" / "knowledge_graph"
HTML_PATH = Path(__file__).resolve().parent / "index.html"

DOMAINS_TEMPLATE = {
    "01_algebra.json": {
        "domain_id": "ALG",
        "domain_name": "Đại số (Algebra)",
        "description": "Phương trình, bất phương trình, bất đẳng thức, đa thức, dãy số và cấp số.",
        "nodes": [
            {
                "id": "ALG_BDT_01",
                "kind": "axiom",
                "topic": "Bất đẳng thức",
                "title": "Tính chất không âm của bình phương",
                "content": "Với mọi số thực a, ta luôn có a^2 >= 0. Dấu '=' xảy ra khi và chỉ khi a = 0.",
                "keywords": "binh phuong khong am bat dang thuc co ban"
            },
            {
                "id": "ALG_BDT_02",
                "kind": "theorem",
                "topic": "Bất đẳng thức",
                "title": "Bất đẳng thức Cauchy (AM-GM) cho 2 số",
                "content": "Với hai số thực không âm a, b: (a + b) / 2 >= sqrt(a * b). Dấu '=' xảy ra khi a = b.",
                "keywords": "cauchy cosi am gm trung binh cong trung binh nhan"
            },
            {
                "id": "ALG_BDT_03",
                "kind": "theorem",
                "topic": "Bất đẳng thức",
                "title": "Bất đẳng thức Cauchy-Schwarz (Bunhiacopxki)",
                "content": "(a^2 + b^2)(x^2 + y^2) >= (ax + by)^2 với mọi số thực a, b, x, y.",
                "keywords": "cauchy schwarz bunhiacopxki bat dang thuc"
            }
        ],
        "edges": [
            {
                "from": "ALG_BDT_01",
                "to": "ALG_BDT_02",
                "rel": "derives",
                "rule": "Khai triển (sqrt(a) - sqrt(b))^2 >= 0"
            },
            {
                "from": "ALG_BDT_01",
                "to": "ALG_BDT_03",
                "rel": "derives",
                "rule": "Xét (ay - bx)^2 >= 0 rồi cộng hai vế với (ax + by)^2"
            }
        ]
    },
    "02_calculus.json": {
        "domain_id": "CAL",
        "domain_name": "Giải tích (Calculus & Analysis)",
        "description": "Giới hạn, đạo hàm, khảo sát hàm số, cực trị, mũ - logarit và nguyên hàm - tích phân.",
        "nodes": [
            {
                "id": "CAL_DH_01",
                "kind": "definition",
                "topic": "Đạo hàm & Cực trị",
                "title": "Định nghĩa đạo hàm tại một điểm",
                "content": "f'(x0) = lim_{x -> x0} (f(x) - f(x0)) / (x - x0).",
                "keywords": "dinh nghia dao ham gioi han"
            },
            {
                "id": "CAL_DH_02",
                "kind": "theorem",
                "topic": "Đạo hàm & Cực trị",
                "title": "Điều kiện cần và đủ để hàm số đạt cực trị (Định lý Fermat)",
                "content": "Nếu f(x) có đạo hàm trên (a; b) và đạt cực trị tại x0 thì f'(x0) = 0 và f'(x) đổi dấu qua x0.",
                "keywords": "cuc tri ham so dao ham bang 0 doi dau"
            },
            {
                "id": "CAL_DH_03",
                "kind": "corollary",
                "topic": "Đạo hàm & Cực trị",
                "title": "Tìm GTLN - GTNN của hàm số liên tục trên đoạn [a; b]",
                "content": "Tính f'(x) = 0 tìm các nghiệm xi thuộc (a; b), sau đó so sánh f(a), f(b) và các giá trị f(xi).",
                "keywords": "gtln gtnn gia tri lon nhat nho nhat tren doan"
            }
        ],
        "edges": [
            {
                "from": "CAL_DH_01",
                "to": "CAL_DH_02",
                "rel": "derives",
                "rule": "Xét dấu tỷ số gia số quanh điểm lân cận x0"
            },
            {
                "from": "CAL_DH_02",
                "to": "CAL_DH_03",
                "rel": "specializes",
                "rule": "Áp dụng định lý Weierstrass trên tập đóng và bị chặn [a; b]"
            }
        ]
    },
    "03_geometry_2d.json": {
        "domain_id": "GEO2D",
        "domain_name": "Hình học phẳng (Plane Geometry)",
        "description": "Hệ thức lượng trong tam giác, đường tròn, tứ giác nội tiếp và tọa độ phẳng Oxy.",
        "nodes": [
            {
                "id": "GEO2D_TG_01",
                "kind": "theorem",
                "topic": "Hệ thức lượng tam giác",
                "title": "Định lý Pythagoras trong tam giác vuông",
                "content": "Trong tam giác vuông: c^2 = a^2 + b^2.",
                "keywords": "pythagoras pitago tam giac vuong canh huyen"
            },
            {
                "id": "GEO2D_TG_02",
                "kind": "theorem",
                "topic": "Hệ thức lượng tam giác",
                "title": "Định lý Cosin trong tam giác",
                "content": "a^2 = b^2 + c^2 - 2*b*c*cos(A).",
                "keywords": "dinh ly cosin tam giac tinh canh tinh goc"
            },
            {
                "id": "GEO2D_TG_03",
                "kind": "property",
                "topic": "Hệ thức lượng tam giác",
                "title": "Diện tích và bán kính ngoại tiếp tam giác đều cạnh a",
                "content": "S = (a^2 * sqrt(3)) / 4 và R = (a * sqrt(3)) / 3.",
                "keywords": "tam giac deu dien tich ban kinh ngoai tiep"
            }
        ],
        "edges": [
            {
                "from": "GEO2D_TG_01",
                "to": "GEO2D_TG_02",
                "rel": "generalizes",
                "rule": "Mở rộng từ góc vuông (cos 90 = 0) sang góc nhọn/tù bất kỳ"
            },
            {
                "from": "GEO2D_TG_01",
                "to": "GEO2D_TG_03",
                "rel": "derives",
                "rule": "Tính đường cao h = a*sqrt(3)/2 bằng Pythagoras rồi suy ra S và R"
            }
        ]
    },
    "04_geometry_3d.json": {
        "domain_id": "GEO3D",
        "domain_name": "Hình học không gian & Oxyz (Solid Geometry)",
        "description": "Quan hệ song song, vuông góc, góc, khoảng cách, khối đa diện, mặt cầu và tọa độ Oxyz.",
        "nodes": [
            {
                "id": "GEO3D_CHOP_01",
                "kind": "definition",
                "topic": "Khối đa diện",
                "title": "Định nghĩa chiều cao hình chóp",
                "content": "Chiều cao h của hình chóp là khoảng cách từ đỉnh S đến mặt phẳng đáy.",
                "keywords": "chieu cao hinh chop khoang cach dinh day"
            },
            {
                "id": "GEO3D_CHOP_02",
                "kind": "theorem",
                "topic": "Khối đa diện",
                "title": "Công thức thể tích khối chóp",
                "content": "V = (1/3) * S_day * h.",
                "keywords": "the tich khoi chop dien tich day chieu cao"
            },
            {
                "id": "GEO3D_CHOP_03",
                "kind": "corollary",
                "topic": "Khối đa diện",
                "title": "Thể tích khối chóp tam giác đều cạnh đáy a, cạnh bên b",
                "content": "h = sqrt(b^2 - a^2/3) => V = (a^2 * sqrt(3) / 12) * sqrt(b^2 - a^2/3).",
                "keywords": "the tich khoi chop tam giac deu canh day canh ben"
            }
        ],
        "edges": [
            {
                "from": "GEO3D_CHOP_01",
                "to": "GEO3D_CHOP_02",
                "rel": "derives",
                "rule": "Tích phân diện tích thiết diện theo chiều cao h"
            },
            {
                "from": "GEO3D_CHOP_02",
                "to": "GEO3D_CHOP_03",
                "rel": "specializes",
                "rule": "Thay S_day và R ngoại tiếp đáy tam giác đều vào công thức chóp"
            },
            {
                "from": "GEO2D_TG_03",
                "to": "GEO3D_CHOP_03",
                "rel": "derives",
                "rule": "Bắc cầu Hình phẳng -> Hình không gian: lấy S và R tam giác đều làm đáy"
            },
            {
                "from": "GEO3D_CHOP_03",
                "to": "CAL_DH_03",
                "rel": "derives",
                "rule": "Bắc cầu Hình không gian -> Giải tích: khảo sát hàm V(x) tìm cực trị"
            }
        ]
    },
    "05_trigonometry.json": {
        "domain_id": "TRIG",
        "domain_name": "Lượng giác (Trigonometry)",
        "description": "Công thức lượng giác cơ bản, cung liên kết, công thức cộng, nhân đôi, hạ bậc và phương trình.",
        "nodes": [
            {
                "id": "TRIG_CB_01",
                "kind": "axiom",
                "topic": "Hệ thức cơ bản",
                "title": "Hệ thức lượng giác cơ bản trên đường tròn đơn vị",
                "content": "sin^2(x) + cos^2(x) = 1 với mọi góc thực x.",
                "keywords": "sin binh cong cos binh bang 1 luong giac co ban"
            },
            {
                "id": "TRIG_CB_02",
                "kind": "theorem",
                "topic": "Công thức nhân đôi & Hạ bậc",
                "title": "Công thức nhân đôi của cos(2x)",
                "content": "cos(2x) = cos^2(x) - sin^2(x) = 2*cos^2(x) - 1 = 1 - 2*sin^2(x).",
                "keywords": "cong thuc nhan doi cos 2x ha bac"
            }
        ],
        "edges": [
            {
                "from": "TRIG_CB_01",
                "to": "TRIG_CB_02",
                "rel": "derives",
                "rule": "Thế sin^2(x) = 1 - cos^2(x) vào công thức cộng cos(x + x)"
            },
            {
                "from": "GEO2D_TG_01",
                "to": "TRIG_CB_01",
                "rel": "equivalent",
                "rule": "Bắc cầu Hình học -> Lượng giác: Pythagoras trên tam giác vuông bán kính 1"
            }
        ]
    },
    "06_combinatorics_prob.json": {
        "domain_id": "COMB",
        "domain_name": "Tổ hợp & Xác suất (Combinatorics & Probability)",
        "description": "Quy tắc đếm, hoán vị, chỉnh hợp, tổ hợp, nhị thức Newton và xác suất biến cố.",
        "nodes": [
            {
                "id": "COMB_CB_01",
                "kind": "definition",
                "topic": "Tổ hợp",
                "title": "Công thức tính số tổ hợp chập k của n",
                "content": "C(n, k) = n! / (k! * (n - k)!) với 0 <= k <= n.",
                "keywords": "to hop chap k cua n giai thua"
            },
            {
                "id": "COMB_XS_01",
                "kind": "definition",
                "topic": "Xác suất",
                "title": "Định nghĩa cổ điển của xác suất",
                "content": "P(A) = n(A) / n(Omega), trong đó Omega là không gian mẫu đồng khả năng.",
                "keywords": "xac suat co dien khong gian mau bien co"
            }
        ],
        "edges": [
            {
                "from": "COMB_CB_01",
                "to": "COMB_XS_01",
                "rel": "derives",
                "rule": "Dùng tổ hợp để đếm số phần tử n(A) và n(Omega)"
            }
        ]
    },
    "07_number_theory.json": {
        "domain_id": "NUM",
        "domain_name": "Số học (Number Theory)",
        "description": "Quan hệ chia hết, ước chung lớn nhất, đồng dư thức, số nguyên tố và phương trình nghiệm nguyên.",
        "nodes": [
            {
                "id": "NUM_DD_01",
                "kind": "definition",
                "topic": "Đồng dư thức",
                "title": "Định nghĩa quan hệ đồng dư modulo m",
                "content": "a ≡ b (mod m) khi và chỉ khi (a - b) chia hết cho m (m nguyên dương).",
                "keywords": "dong du thuc modulo chia het"
            },
            {
                "id": "NUM_DD_02",
                "kind": "theorem",
                "topic": "Đồng dư thức",
                "title": "Định lý nhỏ Fermat",
                "content": "Nếu p là số nguyên tố và a không chia hết cho p thì a^(p - 1) ≡ 1 (mod p).",
                "keywords": "dinh ly nho fermat so nguyen to dong du"
            }
        ],
        "edges": [
            {
                "from": "NUM_DD_01",
                "to": "NUM_DD_02",
                "rel": "derives",
                "rule": "Xét hệ thặng dư thu gọn {a, 2a, ..., (p-1)a} modulo p"
            }
        ]
    }
}


def ensure_storage() -> None:
    """Kiem tra thu muc data/raw/knowledge_graph/ va khoi tao 7 file nganh neu chua co."""
    KG_DIR.mkdir(parents=True, exist_ok=True)
    for fname, template in DOMAINS_TEMPLATE.items():
        fpath = KG_DIR / fname
        if not fpath.exists():
            fpath.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")


def load_all_domains() -> tuple[list[dict], list[dict], list[dict]]:
    """Doc toan bo 7 nganh va gop node/edge kem thong tin file nguon."""
    ensure_storage()
    domains = []
    all_nodes = []
    all_edges = []

    for fpath in sorted(KG_DIR.glob("*.json")):
        data = json.loads(fpath.read_text(encoding="utf-8"))
        fname = fpath.name
        domain_id = data.get("domain_id", fname.split("_")[0].upper())
        domain_name = data.get("domain_name", fname)
        desc = data.get("description", "")

        nodes = data.get("nodes", [])
        edges = data.get("edges", [])
        for n in nodes:
            n_copy = dict(n)
            n_copy["_file"] = fname
            n_copy["_domain_id"] = domain_id
            n_copy["_domain_name"] = domain_name
            all_nodes.append(n_copy)

        for e in edges:
            e_copy = dict(e)
            e_copy["_file"] = fname
            all_edges.append(e_copy)

        domains.append({
            "file": fname,
            "domain_id": domain_id,
            "domain_name": domain_name,
            "description": desc,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "topics": sorted({n.get("topic", "Khác") for n in nodes})
        })

    return domains, all_nodes, all_edges


def normalize_vi(text: str) -> list[str]:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    ascii_text = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
    tokens = re.findall(r"[a-z0-9]+", ascii_text)
    stops = {
        "cho", "toi", "hoi", "cong", "thuc", "tinh", "cua", "la", "gi",
        "ve", "cach", "tim", "viet", "neu", "trong", "khi", "biet", "va",
        "cac", "nhung", "cai", "nay", "kia", "sao", "the", "nao", "vay",
        "may", "bao", "nhieu", "bang", "duoc", "khong", "co", "de", "voi"
    }
    return [t for t in tokens if len(t) >= 2 and t not in stops]


def bm25_top_node(nodes: list[dict], query: str) -> tuple[str | None, float]:
    q_terms = normalize_vi(query)
    if not q_terms or not nodes:
        return None, 0.0

    docs = []
    df = {}
    for n in nodes:
        raw_text = f"{n.get('title', '')} {n.get('keywords', '')} {n.get('content', '')}"
        terms = normalize_vi(raw_text)
        tf = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1
        for t in tf:
            df[t] = df.get(t, 0) + 1
        docs.append((n["id"], len(terms), tf))

    avg_len = sum(d[1] for d in docs) / max(1, len(docs))
    n_docs = len(docs)
    k1, b = 1.5, 0.75

    best_id, best_score = None, 0.0
    for node_id, doc_len, tf in docs:
        score = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            denom = tf[term] + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_len)))
            score += idf * ((tf[term] * (k1 + 1.0)) / denom)
        if score > best_score:
            best_score = score
            best_id = node_id
    return best_id, best_score


def simulate_rag_path(prompt: str) -> dict:
    _, nodes, edges = load_all_domains()
    node_map = {n["id"]: n for n in nodes}

    split_match = re.search(r"\b(tinh|tim|chung minh|hoi|bang bao nhieu|dat gia tri)\b", prompt.lower())
    if split_match:
        idx = split_match.start()
        src_query = prompt[:idx].strip() or prompt
        dst_query = prompt[idx:].strip() or prompt
    else:
        src_query = prompt
        dst_query = prompt

    src_id, src_score = bm25_top_node(nodes, src_query)
    dst_id, dst_score = bm25_top_node(nodes, dst_query)

    if not src_id and not dst_id:
        return {"path": [], "context": ""}

    src_id = src_id or dst_id
    dst_id = dst_id or src_id

    adj = {n["id"]: [] for n in nodes}
    for e in edges:
        if e["from"] in adj and e["to"] in node_map:
            adj[e["from"]].append((e["to"], e.get("rule", ""), e.get("rel", "derives")))

    queue = [(src_id, [src_id], [])]
    visited = {src_id}
    found_nodes = None
    found_rules = None

    while queue:
        curr, path_n, path_r = queue.pop(0)
        if curr == dst_id:
            found_nodes = path_n
            found_rules = path_r
            break
        if len(path_n) >= 7:
            continue
        for nxt, rule, rel in adj.get(curr, []):
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path_n + [nxt], path_r + [(rule, rel)]))

    if found_nodes is None:
        found_nodes = [src_id] if src_id == dst_id else [src_id, dst_id]
        found_rules = []

    parts = []
    path_detail = []
    for i, nid in enumerate(found_nodes):
        n = node_map[nid]
        path_detail.append({
            "id": nid,
            "title": n["title"],
            "domain": n["_domain_name"],
            "edge_after": found_rules[i][0] if i < len(found_rules) else None
        })
        parts.append(f"[{n['title']}: {n['content']}]")
        if i < len(found_rules):
            parts.append(f"-> ({found_rules[i][0]}) ->")

    return {
        "src_id": src_id,
        "dst_id": dst_id,
        "src_score": round(src_score, 3),
        "dst_score": round(dst_score, 3),
        "path": path_detail,
        "context": " ".join(parts)
    }


class MathWorldEditorHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html_bytes = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if parsed.path == "/api/all":
            domains, nodes, edges = load_all_domains()
            self._send_json({
                "dir": str(KG_DIR),
                "domains": domains,
                "nodes": nodes,
                "edges": edges
            })
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        if parsed.path == "/api/save-node":
            ensure_storage()
            target_file = Path(body["file"]).name
            fpath = KG_DIR / target_file
            if not fpath.exists():
                self._send_json({"error": "Khong tim thay file nganh"}, 404)
                return

            data = json.loads(fpath.read_text(encoding="utf-8"))
            node_obj = {
                "id": body["id"].strip(),
                "kind": body.get("kind", "theorem"),
                "topic": body.get("topic", "Chuyên đề chung").strip(),
                "title": body.get("title", "").strip(),
                "content": body.get("content", "").strip(),
                "keywords": body.get("keywords", "").strip()
            }
            old_id = body.get("old_id")

            # Neu doi ID, cap nhat lai ca canh trong tat ca cac file
            if old_id and old_id != node_obj["id"]:
                for fp in KG_DIR.glob("*.json"):
                    d = json.loads(fp.read_text(encoding="utf-8"))
                    changed = False
                    for e in d.get("edges", []):
                        if e["from"] == old_id:
                            e["from"] = node_obj["id"]
                            changed = True
                        if e["to"] == old_id:
                            e["to"] = node_obj["id"]
                            changed = True
                    if changed:
                        fp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

            nodes = data.get("nodes", [])
            replaced = False
            for idx, n in enumerate(nodes):
                if n["id"] == (old_id or node_obj["id"]):
                    nodes[idx] = node_obj
                    replaced = True
                    break
            if not replaced:
                nodes.append(node_obj)
            data["nodes"] = nodes
            fpath.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self._send_json({"ok": True, "id": node_obj["id"]})
            return

        if parsed.path == "/api/delete-node":
            node_id = body.get("id")
            for fp in KG_DIR.glob("*.json"):
                d = json.loads(fp.read_text(encoding="utf-8"))
                orig_n = len(d.get("nodes", []))
                orig_e = len(d.get("edges", []))
                d["nodes"] = [n for n in d.get("nodes", []) if n["id"] != node_id]
                d["edges"] = [e for e in d.get("edges", []) if e["from"] != node_id and e["to"] != node_id]
                if len(d["nodes"]) != orig_n or len(d["edges"]) != orig_e:
                    fp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/add-edge":
            src_id = body["from"].strip()
            dst_id = body["to"].strip()
            rule = body.get("rule", "").strip()
            rel = body.get("rel", "derives")
            if src_id == dst_id:
                self._send_json({"error": "Khong the noi node voi chinh no"}, 400)
                return

            # Luu canh vao file chua node nguon
            saved = False
            for fp in KG_DIR.glob("*.json"):
                d = json.loads(fp.read_text(encoding="utf-8"))
                if any(n["id"] == src_id for n in d.get("nodes", [])):
                    d.setdefault("edges", []).append({
                        "from": src_id,
                        "to": dst_id,
                        "rel": rel,
                        "rule": rule
                    })
                    fp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
                    saved = True
                    break
            if not saved:
                self._send_json({"error": f"Khong tim thay node nguon {src_id}"}, 404)
                return
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/delete-edge":
            src_id = body["from"]
            dst_id = body["to"]
            rule = body.get("rule", "")
            for fp in KG_DIR.glob("*.json"):
                d = json.loads(fp.read_text(encoding="utf-8"))
                orig_len = len(d.get("edges", []))
                d["edges"] = [
                    e for e in d.get("edges", [])
                    if not (e["from"] == src_id and e["to"] == dst_id and e.get("rule", "") == rule)
                ]
                if len(d["edges"]) != orig_len:
                    fp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/test-path":
            prompt = body.get("prompt", "")
            self._send_json(simulate_rag_path(prompt))
            return

        self._send_json({"error": "Not found"}, 404)


def main() -> None:
    ensure_storage()
    host, port = "127.0.0.1", 8080
    print(f"[INFO] KhoaiLM MathWorld Explorer dang chay tai: http://{host}:{port}")
    print(f"[INFO] Thu muc 7 nganh toan hoc: {KG_DIR}")
    server = ThreadingHTTPServer((host, port), MathWorldEditorHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Da tat server.")
        server.server_close()


if __name__ == "__main__":
    main()