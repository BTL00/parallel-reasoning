"""Intent: decide whether a short maths answer equals the reference, independent of its formatting.
Constraints: grading only (stop rules vote with the engine's own cheap normalisation); no eval of model text, only sympy on a whitelisted alphabet.
Boundary conditions: empty answers are wrong; text that cannot be parsed is compared as a string; expressions with free symbols are compared at fixed points.
"""
import functools, re
from sympy import N
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor

TR = standard_transformations + (implicit_multiplication_application, convert_xor)
WORDS = {'sqrt', 'pi', 'sin', 'cos', 'tan', 'log', 'exp', 'I'}

def plain(s):
    """Intent: LaTeX to plain algebra. Constraints: formatting only. Boundary conditions: None becomes ''."""
    s = re.sub(r'\\(left|right|,|!|;|:|quad)', '', s or '').replace('dfrac', 'frac').replace('tfrac', 'frac')
    s = re.sub(r'\\(?:text|mathrm|mbox|textbf)\{([^}]*)\}', r' \1', s)
    s = s.replace('^{\\circ}', '').replace('^\\circ', '').replace('\\%', '').replace('%', '').replace('\\$', '').replace('$', '')
    s = re.sub(r'\\frac(\d)(\d)', r'\\frac{\1}{\2}', s)
    s = re.sub(r'^\s*(-?\d+)\s*\\frac\{(\d+)\}\{(\d+)\}\s*$', r'(\1+\2/\3)', s)
    for _ in range(4):
        s = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'((\1)/(\2))', s); s = re.sub(r'\\sqrt\{([^{}]*)\}', r'sqrt(\1)', s)
    s = re.sub(r'\^\{([^{}]*)\}', r'^(\1)', s); s = re.sub(r'\\sqrt(\d)', r'sqrt(\1)', s)
    s = s.replace('\\pi', ' pi ').replace('\\cdot', '*').replace('\\times', '*')
    s = re.sub(r'(?<=\d),(?=\d{3}(\D|$))', '', s)
    s = re.sub(r'^\s*[a-zA-Z]\s*=\s*', '', s)
    return s.strip().rstrip('.')

@functools.lru_cache(None)
def key(s):
    """Intent: comparable value of an answer. Constraints: tuple of numbers when it parses. Boundary conditions: otherwise the text without spaces."""
    p = plain(s); m = re.match(r'^(-?[\d.]+)\s*(cents|cm|units|inches|degrees|square units|feet|meters|dollars)?$', p)
    if m: p = m.group(1)
    p = re.sub(r'(?<![\d.])0+(?=\d)', '', p)
    text = re.sub(r'\s', '', p)
    if not text or len(text) > 80 or '\\' in text or not re.fullmatch(r'[\w+\-*/^().]+', text) or '__' in text: return text
    if any(len(w) > 1 and w not in WORDS for w in re.findall(r'[A-Za-z]+', p)): return text
    if re.search(r'\^\(?\d{4,}', text): return text
    try:
        e = parse_expr(p, transformations=TR); fs = sorted(e.free_symbols, key=str)
        return tuple(str(complex(N(e.subs({x: 1.37 + 0.61 * i + 0.1 * k for i, x in enumerate(fs)}), 12)).real.__round__(5)) for k in range(2 if fs else 1)) + tuple(map(str, fs))
    except Exception: return text

def same(answer, gold):
    """Intent: the grading decision. Constraints: symmetric. Boundary conditions: an empty answer is wrong; matrices and tuples are compared part by part."""
    if not answer: return False
    if key(answer) == key(gold): return True
    parts = lambda s: [key(x) for x in re.split(r'\\\\|,|&', re.sub(r'\\(begin|end)\{\w+\}|^\(|\)$', '', re.sub(r'\\dfrac|\\tfrac', r'\\frac', s)))]
    a, b = parts(answer), parts(gold)
    return len(a) > 1 and a == b

if __name__ == '__main__':
    good = [('1/4', '\\frac{1}{4}'), ('5', 'x=5'), ('998.5', '\\frac{1997}{2}'), ('5.4', '5.4 \\text{ cents}'), ('2\\sqrt{3}+1', '1+2\\sqrt{3}'), ('p-q', 'p - q'),
            ('20000/\\pi', '\\frac{20000}{\\pi}'), ('1.8', '1 \\frac{4}{5}'), ('1,440', '1440'), ('(-\\infty,2)', '(-\\infty, 2)'), ('631-1', '(631 - 1)'),
            ('\\begin{pmatrix}\\frac{1}{5}\\\\-\\frac{18}{5}\\end{pmatrix}', '\\begin{pmatrix} 1/5 \\\\ -18/5 \\end{pmatrix}'), ('016', '16')]
    bad = [('16', '0'), ('', '5'), ('4', '8'), ('q-p', 'p-q'), ('1,2', '1,3'), ('6366.2', '\\frac{20000}{\\pi}')]
    for a, b in good: assert same(a, b), (a, b, key(a), key(b))
    for a, b in bad: assert not same(a, b), (a, b)
    print('grade self-test ok', len(good) + len(bad))
