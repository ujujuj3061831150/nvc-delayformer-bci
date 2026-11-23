import re
from pathlib import Path

tex = Path('manuscript/main.tex').read_text(encoding='utf-8')

# 1. Abstract
abs_match = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.DOTALL)
abs_words = len(re.sub(r'\\[a-zA-Z]+', ' ', abs_match.group(1)).split()) if abs_match else 0

# 2. Figures and captions
figures = re.findall(r'\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}', tex, re.DOTALL)
fig_captions_words = sum(len(re.search(r'\\caption\{([^}]*)\}', f).group(1).split()) for f in figures if re.search(r'\\caption\{([^}]*)\}', f))

# 3. Tables and captions
tables = re.findall(r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}', tex, re.DOTALL)
tab_captions_words = sum(len(re.search(r'\\caption\{([^}]*)\}', t).group(1).split()) for t in tables if re.search(r'\\caption\{([^}]*)\}', t))

# 4. Extract strictly main body
body_match = re.search(r'\\maketitle\s*(.*?)(?=\\section\*?\{Acknowledgment\}|\\bibliographystyle)', tex, re.DOTALL)
body = body_match.group(1) if body_match else ''

# Remove floats
body = re.sub(r'\\begin\{figure\*?\}.*?\\end\{figure\*?\}', '', body, flags=re.DOTALL)
body = re.sub(r'\\begin\{table\*?\}.*?\\end\{table\*?\}', '', body, flags=re.DOTALL)
body = re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}', '', body, flags=re.DOTALL)
body = re.sub(r'\\begin\{IEEEkeywords\}.*?\\end\{IEEEkeywords\}', '', body, flags=re.DOTALL)

# Display math equations
display_math = re.findall(r'\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}', body, re.DOTALL)
display_math_count = len(display_math)
body_no_math = re.sub(r'\\begin\{equation\*?\}.*?\\end\{equation\*?\}', '', body, flags=re.DOTALL)

# Clean body for words
def get_clean_words(text, strip_inline_math=False):
    text = re.sub(r'%.*?\n', '\n', text)
    text = re.sub(r'\\cite\{[^}]*\}', '', text)
    text = re.sub(r'\\ref\{[^}]*\}', '', text)
    text = re.sub(r'\\eqref\{[^}]*\}', '', text)
    text = re.sub(r'\\label\{[^}]*\}', '', text)
    if strip_inline_math:
        text = re.sub(r'\$[^$]*\$', ' ', text)
    for _ in range(5):
        text = re.sub(r'\\[a-zA-Z]+\*?\{([^{}]*)\}', r'\1', text)
    text = re.sub(r'\\[a-zA-Z]+\*?', ' ', text)
    for ch in ['$', '{', '}', '\\', '^', '_', '~', '%', '&']:
        text = text.replace(ch, ' ')
    words = [w for w in text.split() if w.strip()]
    return len(words)

words_pure = get_clean_words(body_no_math, strip_inline_math=True)
words_standard = get_clean_words(body_no_math, strip_inline_math=False)

print('=== Detailed Manuscript Count Audit for MEP ===')
print(f'1. Abstract Word Count: {abs_words} (Journal limit: 100 - 200 words)')
print(f'2. Number of Figures: {len(figures)}')
print(f'3. Number of Tables: {len(tables)}')
print(f'4. Total Illustrations (Figures + Tables): {len(figures) + len(tables)} (Journal limit: <= 12)')
print(f'5. Figure Captions Words: {fig_captions_words}')
print(f'6. Table Captions Words: {tab_captions_words}')
print(f'7. Display Math Equations: {display_math_count}')
print(f'8. Pure Prose Words (excluding all math): {words_pure} words')
print(f'9. Standard Main Text Word Count (inclusive of inline parameters): {words_standard} words')
print(f'10. MEP Official Full Paper Word Limit: 5,000 words')
print(f'11. Margin under limit: {5000 - words_standard} words remaining!')
