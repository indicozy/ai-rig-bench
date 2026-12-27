"""Parse MediaWiki HTML tables into rectangular grids (rowspan/colspan expanded).

Stdlib only. parse(html) returns the wikitable elements; grid(rows) expands spans.
"""
from html.parser import HTMLParser

class TP(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []   # list of dict(rows=[[cell]], caption, sec)
        self.stack = []    # nested table stack
        self.cell = None; self.row = None
        self.heading = ''; self.htxt = None
        self.skip = 0
    def handle_starttag(self, t, a):
        a = dict(a)
        if t == 'table' and 'wikitable' in a.get('class', ''):
            self.stack.append(dict(rows=[], sec=self.heading, cap=''))
            self.tables.append(self.stack[-1])
        elif t == 'table':
            self.stack.append(None)
        elif t == 'tr' and self.stack and self.stack[-1] is not None:
            self.row = []
        elif t in ('td', 'th') and self.row is not None and self.stack and self.stack[-1] is not None:
            self.cell = dict(txt=[], th=t == 'th', span=int(a.get('colspan', 1) or 1), rs=int(a.get('rowspan', 1) or 1))
        elif t in ('h2', 'h3', 'h4') :
            self.htxt = []
        elif t == 'sup' or t == 'style' or t == 'script':
            self.skip += 1
        elif t == 'br' and self.cell is not None:
            self.cell['txt'].append(' ')
    def handle_endtag(self, t):
        if t in ('h2', 'h3', 'h4') and self.htxt is not None:
            self.heading = ''.join(self.htxt).strip(); self.htxt = None
        elif t == 'sup' or t == 'style' or t == 'script':
            self.skip = max(0, self.skip - 1)
        elif t in ('td', 'th') and self.cell is not None:
            self.cell['txt'] = ' '.join(''.join(self.cell['txt']).split())
            self.row.append(self.cell); self.cell = None
        elif t == 'tr' and self.row is not None:
            if self.stack and self.stack[-1] is not None:
                self.stack[-1]['rows'].append(self.row)
            self.row = None
        elif t == 'table' and self.stack:
            self.stack.pop()
    def handle_data(self, d):
        if self.skip: return
        if self.cell is not None: self.cell['txt'].append(d)
        if self.htxt is not None: self.htxt.append(d)

def parse(html):
    p = TP(); p.feed(html); return p.tables

def grid(rows):
    """Expand rowspan/colspan into a rectangular grid of cell texts."""
    out = []; pending = {}
    for r in rows:
        line = []; col = 0; cells = list(r)
        i = 0
        while True:
            while col in pending:
                txt, left = pending[col]
                line.append(txt)
                if left <= 1: del pending[col]
                else: pending[col] = (txt, left - 1)
                col += 1
            if i >= len(cells): break
            c = cells[i]; i += 1
            for k in range(c['span']):
                line.append(c['txt'])
                if c['rs'] > 1: pending[col] = (c['txt'], c['rs'] - 1)
                col += 1
        out.append(line)
    # flush pending that extend past last row
    return out

