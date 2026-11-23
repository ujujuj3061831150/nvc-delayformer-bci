import re
from pathlib import Path

tex = Path('manuscript/main.tex').read_text(encoding='utf-8')
supp = Path('reports/Supplementary_Material.tex').read_text(encoding='utf-8')
bib = Path('manuscript/references.bib').read_text(encoding='utf-8')

# parse bib entries
entries = {}
for m in re.finditer(r'@(\w+)\{([^,]+),\s*(.*?)\n\}', bib, re.DOTALL):
    key = m.group(2).strip()
    body = m.group(3)
    fields = {}
    for line in body.splitlines():
        line = line.strip()
        fm = re.match(r'(\w+)\s*=\s*[\"{](.*?)[\"}],?$', line)
        if fm:
            fields[fm.group(1).lower()] = fm.group(2).strip()
    entries[key] = fields

# read main.bbl to get the exact citation order [1]..[36]
bbl = Path('manuscript/main.bbl').read_text(encoding='utf-8')
order = re.findall(r'\\bibitem\{([^}]+)\}', bbl)

def get_sentences(text, key):
    sents = []
    paras = text.split('\n\n')
    for p in paras:
        if key in p:
            # find sentence containing \cite{...key...}
            sub = re.split(r'(?<=[.!?])\s+', p)
            for s in sub:
                if key in s:
                    s_clean = ' '.join(s.strip().split())
                    sents.append(s_clean)
    return sents

for idx, key in enumerate(order, 1):
    f = entries.get(key, {})
    title = f.get('title', '').replace('{', '').replace('}', '')
    author = f.get('author', '')
    journal = f.get('journal', f.get('booktitle', ''))
    year = f.get('year', '')
    doi = f.get('doi', '')
    
    s_main = get_sentences(tex, key)
    s_supp = get_sentences(supp, key)
    
    print(f"=== [{idx}] {key} ({year}) ===")
    print(f"Title: {title}")
    print(f"Authors: {author}")
    print(f"Venue: {journal}, {year}. DOI: {doi}")
    print("Citations in main.tex:")
    for s in s_main:
        print(f"  * {s}")
    if s_supp:
        print("Citations in supp:")
        for s in s_supp:
            print(f"  * {s}")
    print("-" * 60)
