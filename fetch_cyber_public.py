"""Build a public, ungated cyber text corpus -> data/raw/cyber_public.jsonl  (one {"text": ...} per line).

  python fetch_cyber_public.py                 # MITRE ATT&CK, CWE, CAPEC, CISA KEV, Sigma rules
  python fetch_cyber_public.py --nvd           # + NVD CVE descriptions (~165 API pages, ~20 min, resumable)

Raw downloads are cached in data/raw/ so re-runs are fast. Licenses / terms:
  MITRE ATT&CK, CWE, CAPEC: free to use with MITRE's copyright notice (mitre.org/about/terms-of-use)
  CISA KEV: US-government public data
  Sigma rules: Detection Rule License 1.1 (keep attribution to SigmaHQ)
  NVD: US-government public data
"""
import argparse, io, json, os, re, time, urllib.request, zipfile
import xml.etree.ElementTree as ET

RAW = "data/raw"
OUT = "data/raw/cyber_public.jsonl"
UA = {"User-Agent": "Mozilla/5.0 (compatible; data-fetch)"}

URLS = {
    "attack": "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json",
    "cwe": "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip",
    "capec": "https://capec.mitre.org/data/xml/capec_latest.xml",
    "kev": "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json",
    "sigma": "https://github.com/SigmaHQ/sigma/archive/refs/heads/master.zip",
}


def download(key, ext):
    os.makedirs(RAW, exist_ok=True)
    path = f"{RAW}/{key}.{ext}"
    if not os.path.exists(path):
        print(f"  downloading {key} ...", flush=True)
        req = urllib.request.Request(URLS[key], headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r, open(path + ".tmp", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(path + ".tmp", path)
    return path


def clean(s):
    s = re.sub(r"\(Citation: [^)]*\)", "", s or "")        # ATT&CK citation markers
    s = re.sub(r"\[([^\]]+)\]\((?:https?://)?[^)]*\)", r"\1", s)  # markdown links -> text
    s = re.sub(r"<code>|</code>", "`", s)
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


# ---------------- MITRE ATT&CK ----------------
def attack_docs():
    objs = json.load(open(download("attack", "json")))["objects"]
    by_id = {o["id"]: o for o in objs}
    live = lambda o: not o.get("revoked") and not o.get("x_mitre_deprecated")
    ext_id = lambda o: next((r["external_id"] for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), "")
    rel = {}  # (target_id, relationship_type) -> [(source_obj, description)]
    for o in objs:
        if o["type"] == "relationship" and live(o) and o.get("source_ref") in by_id and o.get("target_ref") in by_id:
            rel.setdefault((o["target_ref"], o["relationship_type"]), []).append((by_id[o["source_ref"]], o.get("description", "")))
            rel.setdefault((o["source_ref"], "fwd:" + o["relationship_type"]), []).append((by_id[o["target_ref"]], o.get("description", "")))
    n = 0
    for o in objs:
        if not live(o):
            continue
        t, name, desc = o["type"], o.get("name", ""), clean(o.get("description"))
        if not name or not desc:
            continue
        eid = ext_id(o)
        if t == "attack-pattern":
            tactics = ", ".join(p["phase_name"] for p in o.get("kill_chain_phases", []))
            parts = [f"MITRE ATT&CK technique {eid}: {name}", f"Tactics: {tactics}" if tactics else "",
                     f"Platforms: {', '.join(o.get('x_mitre_platforms', []))}" if o.get("x_mitre_platforms") else "",
                     f"Data sources: {', '.join(o.get('x_mitre_data_sources', []))}" if o.get("x_mitre_data_sources") else "",
                     "", desc]
            if o.get("x_mitre_detection"):
                parts += ["", "Detection: " + clean(o["x_mitre_detection"])]
            mit = rel.get((o["id"], "mitigates"), [])
            if mit:
                parts += ["", "Mitigations:"] + [f"- {s.get('name')} ({ext_id(s)}): {clean(d)}" for s, d in mit]
            usedby = [s.get("name") for s, _ in rel.get((o["id"], "uses"), []) if s["type"] in ("intrusion-set", "malware", "tool")]
            if usedby:
                parts += ["", "Used by: " + ", ".join(sorted(set(usedby)))]
            text = "\n".join(parts)
        elif t in ("intrusion-set", "malware", "tool", "campaign"):
            kind = {"intrusion-set": "threat group", "malware": "malware", "tool": "tool", "campaign": "campaign"}[t]
            aliases = [a for a in (o.get("aliases") or o.get("x_mitre_aliases") or []) if a != name]
            uses = [s.get("name") + f" ({ext_id(s)})" for s, _ in rel.get((o["id"], "fwd:uses"), []) if s["type"] == "attack-pattern"]
            text = f"MITRE ATT&CK {kind} {eid}: {name}\n" + (f"Also known as: {', '.join(aliases)}\n" if aliases else "") + "\n" + desc
            if uses:
                text += "\n\nTechniques used: " + ", ".join(sorted(set(uses)))
        elif t == "course-of-action":
            text = f"MITRE ATT&CK mitigation {eid}: {name}\n\n{desc}"
        elif t == "x-mitre-tactic":
            text = f"MITRE ATT&CK tactic {eid}: {name}\n\n{desc}"
        else:
            continue
        n += 1
        yield text
    print(f"  attack: {n} docs")


# ---------------- CWE / CAPEC (generic XML flattener) ----------------
SKIP = {"Related_Weaknesses", "Related_Attack_Patterns", "References", "Reference", "Content_History", "Taxonomy_Mappings",
        "Mapping_Notes", "Notes", "Alternate_Terms_ignored", "Weakness_Ordinalities", "Related_Weakness"}


def tag(e):
    return e.tag.split("}")[-1]


def flatten(e, depth=0):
    """Render an XML element as indented 'Label: text' lines."""
    name = tag(e)
    if name in SKIP:
        return []
    kids = [k for k in e if tag(k) not in SKIP]
    own = clean(" ".join("".join(e.itertext()).split())) if not kids else clean(" ".join((e.text or "").split()))
    label = name.replace("_", " ")
    attrs = " ".join(f"{v}" for k, v in e.attrib.items() if k in ("Scope", "Impact", "Phase", "Step", "Title") and v)
    lines = []
    if not kids:
        if own:
            lines.append("  " * depth + (f"{label}: {own}" if depth else own))
    else:
        head = label + (f" ({attrs})" if attrs else "")
        lines.append("  " * depth + head + (f": {own}" if own else ":"))
        for k in kids:
            lines += flatten(k, depth + 1)
    return lines


def xml_docs(root, item_tag, title_fmt, label):
    n = 0
    for e in root.iter():
        if tag(e) == item_tag and e.attrib.get("Name") and e.attrib.get("Status") not in ("Deprecated",):
            body = "\n".join(l for k in e for l in flatten(k))
            if len(body) < 80:
                continue
            n += 1
            yield title_fmt.format(id=e.attrib.get("ID"), name=e.attrib["Name"]) + "\n" + (f"Abstraction: {e.attrib['Abstraction']}\n" if e.attrib.get("Abstraction") else "") + "\n" + body
    print(f"  {label}: {n} docs")


def cwe_docs():
    z = zipfile.ZipFile(download("cwe", "zip"))
    root = ET.fromstring(z.read(next(n for n in z.namelist() if n.endswith(".xml"))))
    yield from xml_docs(root, "Weakness", "CWE-{id}: {name} (Common Weakness Enumeration)", "cwe")


def capec_docs():
    root = ET.parse(download("capec", "xml")).getroot()
    yield from xml_docs(root, "Attack_Pattern", "CAPEC-{id}: {name} (Common Attack Pattern Enumeration)", "capec")


# ---------------- CISA KEV ----------------
def kev_docs():
    vs = json.load(open(download("kev", "json")))["vulnerabilities"]
    for v in vs:
        yield (f"CISA Known Exploited Vulnerability {v['cveID']}: {v['vulnerabilityName']}\n"
               f"Vendor/product: {v['vendorProject']} {v['product']}\nDate added to KEV: {v['dateAdded']}\n"
               f"Known ransomware campaign use: {v.get('knownRansomwareCampaignUse', 'Unknown')}\n\n"
               f"{v['shortDescription']}\n\nRequired action: {v['requiredAction']}")
    print(f"  kev: {len(vs)} docs")


# ---------------- Sigma rules ----------------
def sigma_docs():
    z = zipfile.ZipFile(download("sigma", "zip"))
    n = 0
    for name in z.namelist():
        if re.search(r"/rules[^/]*/.*\.ya?ml$", name):
            txt = z.read(name).decode("utf-8", "ignore").strip()
            if 100 < len(txt) < 20000:
                n += 1
                yield "Sigma detection rule (" + name.split("/", 1)[1] + "):\n\n" + txt
    print(f"  sigma: {n} docs")


# ---------------- NVD (optional, rate-limited, resumable) ----------------
def nvd_docs():
    d = f"{RAW}/nvd"
    os.makedirs(d, exist_ok=True)
    start, total, page = 0, None, 2000
    while total is None or start < total:
        p = f"{d}/{start:07d}.json"
        if not os.path.exists(p):
            url = f"https://services.nvd.nist.gov/rest/json/cves/2.0?resultsPerPage={page}&startIndex={start}"
            for attempt in range(6):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                        data = r.read()
                    break
                except Exception as ex:  # 403/429/503 are common: back off
                    print(f"  nvd page {start}: {ex}; retry in {15 * (attempt + 1)}s", flush=True)
                    time.sleep(15 * (attempt + 1))
            else:
                raise SystemExit("NVD kept failing; re-run to resume from the cached pages")
            open(p, "wb").write(data)
            time.sleep(7)  # no API key: 5 requests / 30 s
        j = json.load(open(p))
        total = j["totalResults"]
        print(f"\r  nvd {min(start + page, total)}/{total}", end="", flush=True)
        for it in j["vulnerabilities"]:
            c = it["cve"]
            desc = next((x["value"] for x in c.get("descriptions", []) if x["lang"] == "en"), "")
            if not desc or desc.startswith("** REJECT"):
                continue
            m = (c.get("metrics", {}).get("cvssMetricV31") or c.get("metrics", {}).get("cvssMetricV40") or [None])[0]
            sev = f"Severity: {m['cvssData']['baseSeverity']} (CVSS {m['cvssData']['baseScore']})\n" if m else ""
            cwes = sorted({x["value"] for w in c.get("weaknesses", []) for x in w["description"] if x["value"].startswith("CWE")})
            yield (f"{c['id']}\nPublished: {c['published'][:10]}\n{sev}" + (f"Weakness: {', '.join(cwes)}\n" if cwes else "") + f"\n{desc}")
        start += page
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvd", action="store_true", help="also fetch NVD CVE descriptions (slow, resumable)")
    a = ap.parse_args()
    srcs = [attack_docs, cwe_docs, capec_docs, kev_docs, sigma_docs] + ([nvd_docs] if a.nvd else [])
    n = 0
    os.makedirs(RAW, exist_ok=True)
    with open(OUT + ".tmp", "w", encoding="utf-8") as f:
        for s in srcs:
            for text in s():
                f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                n += 1
    os.replace(OUT + ".tmp", OUT)
    print(f"wrote {n} docs -> {OUT} ({os.path.getsize(OUT)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
