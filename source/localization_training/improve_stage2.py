import json
from pathlib import Path

root = Path(__file__).parent
notebook = json.loads((root / '02_Localization_CPU_Episode.ipynb').read_text(encoding='utf-8'))
cell = notebook['cells'][10]
source = ''.join(cell['source'])
start = source.index('        terms = set(re.findall', source.index('    def search('))
end = source.index('        self.trace.append', start)
replacement = '''        import math
        stop = {"the", "and", "for", "with", "that", "this", "from", "have", "you", "are", "not", "but", "when", "should", "can", "will", "use", "using", "into", "would", "there", "file", "files", "code"}
        def tokens(value):
            return {t for t in re.findall(r'[a-zA-Z][a-zA-Z0-9]*', value.lower()) if len(t) >= 3 and t not in stop}
        terms = tokens(query)
        candidates = []
        frequency = Counter()
        for path, content in self.files.items():
            lines = content.split('\\n')
            path_terms = tokens(path)
            matched = path_terms & terms
            line_matches = []
            for number, line in enumerate(lines, 1):
                overlap = tokens(line) & terms
                if overlap:
                    matched |= overlap
                    line_matches.append((number, line, overlap))
            if matched:
                frequency.update(matched)
                candidates.append((path, path_terms, line_matches, matched))
        total = max(1, len(self.files))
        weight = {term: math.log((total + 1) / (frequency[term] + 1)) + 1 for term in terms}
        ranked = []
        for path, path_terms, matches, matched in candidates:
            path_score = sum(weight[t] for t in path_terms & terms)
            best = max(matches, key=lambda x: sum(weight[t] for t in x[2]), default=(1, '', set()))
            line_score = sum(weight[t] for t in best[2])
            score_value = 2 * path_score + line_score + 0.2 * sum(weight[t] for t in matched)
            ranked.append((-score_value, path, best[0], best[1][:250]))
        result = [dict(file=p,line=n,preview=t) for _,p,n,t in sorted(ranked)[:k]]
'''
source = source[:start] + replacement + source[end:]
source = source.replace("hits = episode.search(task['problem_statement'][:500])", "hits = episode.search(task['problem_statement'][:500], k=10)\nprint('Ranked search candidates:', hits)")
cell['source'] = source.splitlines(keepends=True)
notebook['cells'][0]['source'].append('\nSearch ranks filename and source matches using term frequency. This is a heuristic baseline, not model inference. Snapshot identity mismatches remain unverified.\n')
notebook['cells'][12]['source'] = [line.replace('scripted_first_lexical_hit', 'scripted_ranked_lexical_hit') for line in notebook['cells'][12]['source']]
output = root / '02_Localization_CPU_Episode_Search_Fix.ipynb'
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
for c in notebook['cells']:
    if c['cell_type'] == 'code':
        compile(''.join(c['source']), '<notebook>', 'exec')
print('Compiled all notebook cells:', output)
