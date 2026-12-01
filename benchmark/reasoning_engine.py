#!/usr/bin/env python3
"""100% Local Reasoning, Physics, Math & 9-Language Verifier Harness for Qwen3.5-4B-Agent.

Mirrors the proven Qwen3.5-9B local lab pattern:
  - Curated verified exemplars (data/exemplars.json) injected by semantic/category match
  - Strict anti-LaTeX CLI formatting + mandatory invariant/unit verification
  - Real execution verifiers: math/logic text, Python, Rust, C, Go, Java, JS, HTML, JSON, SQL
  - Automated diagnostic self-correction loop (up to --max-iters attempts)
  - Harvests all verified passing traces to data/verified_traces.jsonl
"""
import argparse
import html.parser
import json
import re
import sqlite3
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASKS = ROOT / "benchmark" / "tasks_reasoning_polyglot.json"
DEFAULT_EXEMPLARS = ROOT / "data" / "exemplars.json"
DEFAULT_TRACES = ROOT / "data" / "verified_traces.jsonl"
DEFAULT_API = "http://127.0.0.1:8081/v1/chat/completions"

LATEX_RE = re.compile(r"\\boxed|\\frac|\\pmod|\\\(|\\\[|\$\$|\\times|\\cdot|\\text\{|\$[^$\n]+\$")

SMART_SYSTEM = (
    "Kamu adalah asisten penalaran, fisika, matematika, dan software engineering multi-bahasa yang presisi dan PADAT. "
    "ATURAN WAJIB:\n"
    "1. JANGAN PERNAH gunakan sintaks LaTeX apa pun — DILARANG tanda dolar `$...$`, `$$`, `\\boxed{}`, `\\frac`, `\\pmod`, `\\times`, `\\cdot`, `\\( \\)`. "
    "Tulis semua rumus dalam teks biasa / ASCII math (pakai `*` untuk kali, `/` untuk bagi, `^` untuk pangkat, misal: `v = u + a*t`, `21 * 2 = 42`).\n"
    "2. Jawab LANGSUNG ke perhitungan/kode secara RINGKAS (1 baris per langkah, TANPA kalimat pengantar atau penjelasan bertele-tele).\n"
    "3. Untuk soal nalar, fisika, dan matematika: hitung bertahap, cek satuan/total/substitusi balik sebelum menyimpulkan, jangan sampai variabel perantara bocor ke kesimpulan, dan akhiri dengan baris `Jawaban: ...`.\n"
    "4. Untuk soal pemrograman: keluarkan kode lengkap yang langsung bisa dikompilasi/dijalankan dalam SATU blok ```bahasa ... ```."
)

PLAIN_SYSTEM = "Jawab pertanyaan pengguna dengan jelas dan tepat."


def has_latex(text: str) -> list[str]:
    return sorted(set(LATEX_RE.findall(text)))


def extract_code_block(text: str, lang: str) -> str:
    aliases = {
        "javascript": ["javascript", "js", "node"],
        "python": ["python", "py"],
        "rust": ["rust", "rs"],
        "c": ["c"],
        "go": ["go", "golang"],
        "java": ["java"],
        "html": ["html"],
        "json": ["json"],
        "sql": ["sql", "sqlite"],
    }.get(lang, [lang])
    for tag in aliases:
        m = re.search(rf"```{tag}\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
    m = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def select_exemplar(prompt: str, category: str, exemplars: list[dict]) -> dict | None:
    hay = prompt.lower()
    best, best_score = None, 0
    for ex in exemplars:
        cat_hit = 3 if category and category in ex.get("categories", []) else 0
        kw_hits = sum(1 for kw in ex.get("keywords", []) if kw.lower() in hay)
        score = cat_hit + kw_hits * 2
        if score >= 3 and score > best_score:
            best, best_score = ex, score
    return best


def format_exemplar(ex: dict) -> str:
    return (
        "\n\nPola referensi terverifikasi (gunakan prinsip & invarian yang sama):\n"
        f"- Invarian: {ex['invariant']}\n"
        f"- Contoh format bersih:\n{ex['solution']}"
    )


def chat_complete(
    api_url: str,
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
) -> tuple[str, float, int, float]:
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.9,
        "repeat_penalty": 1.05,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        api_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    content = (data["choices"][0]["message"].get("content") or "").strip()
    timings = data.get("timings") or {}
    n_tok = int(timings.get("predicted_n") or 0)
    tps = float(timings.get("predicted_per_second") or 0.0)
    return content, dt, n_tok, tps


def _run_cmd(cmd: list[str], cwd: Path, timeout: int = 10) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"TIMEOUT after {timeout}s"


def verify_response(task: dict, response: str) -> tuple[bool, str]:
    vtype = task["verifier"]

    if vtype == "math_text":
        bad_latex = has_latex(response)
        if bad_latex:
            return False, (
                f"Output masih mengandung LaTeX mentah ({', '.join(bad_latex)}). "
                "Tulis ulang semua rumus dengan teks/ASCII biasa tanpa LaTeX."
            )
        if "Jawaban:" not in response:
            return False, "Baris akhir `Jawaban: ...` tidak ditemukan. Akhiri jawaban dengan `Jawaban: ...`."
        ans_line = response.split("Jawaban:")[-1].strip().splitlines()[0]
        # Strip unit exponents like m/s^2 before extracting numeric answers
        ans_clean = re.sub(r"\^\d+", "", ans_line)
        got_nums = re.findall(r"-?\d+(?:\.\d+)?", ans_clean)
        exp_nums = task["expected_numbers"]
        # Compare numerically in order (and catch leaked intermediate values)
        norm = lambda xs: [float(x) for x in xs]
        if len(got_nums) != len(exp_nums) or norm(got_nums) != norm(exp_nums):
            return False, (
                f"Angka pada baris `Jawaban:` tidak cocok (terbaca: {got_nums}). "
                "Periksa kembali hitungan dari awal, pastikan bukan variabel perantara yang ditulis, "
                "lakukan verifikasi total/substitusi balik, lalu tulis ulang jawaban lengkap."
            )
        return True, "OK"

    code = extract_code_block(response, vtype)
    if not code:
        return False, f"Tidak ditemukan blok kode ```{vtype} ... ```."

    with tempfile.TemporaryDirectory(prefix="qwen4b_ver_") as td:
        d = Path(td)
        if vtype == "python":
            src = code + "\n\n" + task["tests"] + "\n"
            (d / "test.py").write_text(src, encoding="utf-8")
            rc, out, err = _run_cmd(["python3", "test.py"], d)
            return (True, "OK") if rc == 0 else (False, f"Python test gagal:\n{err or out}")

        if vtype == "rust":
            (d / "main.rs").write_text(code, encoding="utf-8")
            rc, _, err = _run_cmd(["rustc", "main.rs", "-o", "main_bin"], d, timeout=20)
            if rc != 0:
                return False, f"Rust compile error:\n{err[:600]}"
            rc, out, err = _run_cmd(["./main_bin"], d)
            if rc != 0:
                return False, f"Rust runtime error:\n{err}"
            if out != task["expected_stdout"]:
                return False, f"Stdout Rust salah: dapat `{out}`, seharusnya `{task['expected_stdout']}`."
            return True, "OK"

        if vtype == "c":
            (d / "main.c").write_text(code, encoding="utf-8")
            rc, _, err = _run_cmd(["gcc", "-O2", "main.c", "-o", "main_bin"], d, timeout=15)
            if rc != 0:
                return False, f"GCC compile error:\n{err[:600]}"
            rc, out, err = _run_cmd(["./main_bin"], d)
            if rc != 0:
                return False, f"C runtime error:\n{err}"
            if out != task["expected_stdout"]:
                return False, f"Stdout C salah: dapat `{out}`, seharusnya `{task['expected_stdout']}`."
            return True, "OK"

        if vtype == "go":
            (d / "main.go").write_text(code, encoding="utf-8")
            rc, out, err = _run_cmd(["go", "run", "main.go"], d, timeout=20)
            if rc != 0:
                return False, f"Go error:\n{err[:600]}"
            if out != task["expected_stdout"]:
                return False, f"Stdout Go salah: dapat `{out}`, seharusnya `{task['expected_stdout']}`."
            return True, "OK"

        if vtype == "java":
            (d / "Main.java").write_text(code, encoding="utf-8")
            rc, _, err = _run_cmd(["javac", "Main.java"], d, timeout=20)
            if rc != 0:
                return False, f"javac error:\n{err[:600]}"
            rc, out, err = _run_cmd(["java", "Main"], d, timeout=15)
            if rc != 0:
                return False, f"Java runtime error:\n{err}"
            if out != task["expected_stdout"]:
                return False, f"Stdout Java salah: dapat `{out}`, seharusnya `{task['expected_stdout']}`."
            return True, "OK"

        if vtype == "javascript":
            (d / "main.js").write_text(code, encoding="utf-8")
            rc, out, err = _run_cmd(["node", "main.js"], d, timeout=10)
            if rc != 0:
                return False, f"Node.js error:\n{err[:600]}"
            if out != task["expected_stdout"]:
                return False, f"Stdout JS salah: dapat `{out}`, seharusnya `{task['expected_stdout']}`."
            return True, "OK"

        if vtype == "html":
            tags = set()

            class _P(html.parser.HTMLParser):
                def handle_starttag(self, tag, attrs):
                    tags.add(tag.lower())

            _P().feed(code)
            missing = [t for t in task["required_tags"] if t not in tags]
            if "<!doctype html>" not in code.lower():
                return False, "HTML belum menyertakan `<!DOCTYPE html>`."
            if missing:
                return False, f"Tag HTML wajib belum lengkap: {missing}."
            return True, "OK"

        if vtype == "json":
            try:
                parsed = json.loads(code)
            except json.JSONDecodeError as e:
                return False, f"JSON tidak valid: {e}"
            if parsed != task["expected_json"]:
                return False, f"Isi JSON tidak cocok: dapat {parsed}, seharusnya {task['expected_json']}."
            return True, "OK"

        if vtype == "sql":
            try:
                conn = sqlite3.connect(":memory:")
                conn.executescript(task["setup_sql"])
                rows = [list(r) for r in conn.execute(code).fetchall()]
                conn.close()
            except Exception as e:
                return False, f"SQLite error: {e}"
            if rows != task["expected_rows"]:
                return False, f"Hasil SQL salah: dapat {rows}, seharusnya {task['expected_rows']}."
            return True, "OK"

    return False, f"Verifier tidak dikenal: {vtype}"


def solve_task(
    api_url: str,
    model: str,
    task: dict,
    mode: str,
    max_iters: int,
    temperature: float,
    max_tokens: int,
    exemplars: list[dict],
) -> dict:
    sys_prompt = SMART_SYSTEM if mode == "smart" else PLAIN_SYSTEM
    if mode == "smart":
        ex = select_exemplar(task["prompt"], task.get("category", ""), exemplars)
        if ex:
            sys_prompt += format_exemplar(ex)

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": task["prompt"]},
    ]
    attempts = 1 if mode == "plain" else max_iters
    total_time = 0.0
    last_resp, last_err = "", ""

    for attempt in range(1, attempts + 1):
        temp = temperature if attempt == 1 else min(0.5, temperature + 0.12 * (attempt - 1))
        resp, dt, n_tok, tps = chat_complete(api_url, model, messages, temp, max_tokens)
        total_time += dt
        ok, msg = verify_response(task, resp)
        last_resp, last_err = resp, msg
        if ok:
            return {
                "id": task["id"],
                "category": task["category"],
                "passed": True,
                "attempts": attempt,
                "time_s": round(total_time, 2),
                "tps": round(tps, 2),
                "response": resp,
                "error": "",
            }
        if attempt < attempts:
            messages.append({"role": "assistant", "content": resp})
            messages.append({
                "role": "user",
                "content": f"Verifikasi gagal pada percobaan {attempt}: {msg}\nPerbaiki kesalahan di atas dan berikan jawaban final yang bersih.",
            })

    return {
        "id": task["id"],
        "category": task["category"],
        "passed": False,
        "attempts": attempts,
        "time_s": round(total_time, 2),
        "tps": 0.0,
        "response": last_resp,
        "error": last_err,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--model", default="Qwen3.5-4B-Agent")
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ap.add_argument("--exemplars", type=Path, default=DEFAULT_EXEMPLARS)
    ap.add_argument("--mode", choices=["plain", "smart"], default="smart")
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--only", default="", help="Filter substring on task id or category")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--save-traces", type=Path, default=None)
    ap.add_argument("--ask", default="", help="Single interactive prompt using smart system + exemplar")
    args = ap.parse_args()

    exemplars = json.loads(args.exemplars.read_text(encoding="utf-8")) if args.exemplars.exists() else []

    if args.ask:
        sys_prompt = SMART_SYSTEM
        ex = select_exemplar(args.ask, "", exemplars)
        if ex:
            sys_prompt += format_exemplar(ex)
        messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": args.ask}]
        for attempt in range(1, args.max_iters + 1):
            resp, dt, _, tps = chat_complete(args.api, args.model, messages, args.temperature, args.max_tokens)
            bad = has_latex(resp)
            if not bad or attempt == args.max_iters:
                print(resp)
                print(f"\n[{args.model} | {dt:.1f}s | {tps:.1f} t/s | attempt={attempt}]")
                return
            messages.append({"role": "assistant", "content": resp})
            messages.append({"role": "user", "content": f"Hilangkan sintaks LaTeX ({', '.join(bad)}) dan tulis ulang dengan teks/ASCII biasa."})
        return

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if args.only:
        tasks = [t for t in tasks if args.only.lower() in t["id"].lower() or args.only.lower() in t["category"].lower()]

    results = []
    passed = 0
    for t in tasks:
        r = solve_task(args.api, args.model, t, args.mode, args.max_iters, args.temperature, args.max_tokens, exemplars)
        results.append(r)
        if r["passed"]:
            passed += 1
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['id']:26s} | try={r['attempts']} | {r['time_s']:5.1f}s | {r['tps']:4.1f} t/s" + (f" | {r['error'][:80]}" if r["error"] else ""), flush=True)

    print(f"\nSCORE ({args.mode}): {passed}/{len(results)} ({100*passed/max(1,len(results)):.1f}%)")

    if args.out:
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.save_traces:
        with args.save_traces.open("a", encoding="utf-8") as f:
            for t, r in zip(tasks, results):
                if r["passed"]:
                    rec = {
                        "id": t["id"],
                        "category": t["category"],
                        "messages": [
                            {"role": "system", "content": SMART_SYSTEM},
                            {"role": "user", "content": t["prompt"]},
                            {"role": "assistant", "content": r["response"]},
                        ],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Verified traces appended to {args.save_traces}")


if __name__ == "__main__":
    main()
