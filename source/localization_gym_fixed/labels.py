"""Compile unified diffs against old source. Standard library only."""
import ast
import itertools
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath


class Invalid(ValueError):
    """An input that must not produce a scored episode."""


def safe_path(value):
    if (not value or "\\" in value or ":" in value or
            any(x in {"", ".", "..", ".git"} for x in value.lower().split("/")) or
            any(ord(c) < 32 for c in value)):
        raise Invalid("unsafe_or_unsupported_path")
    return value


def header_path(line, prefix):
    value = line[4:].split("\t", 1)[0]
    if value == "/dev/null":
        return None
    if not value.startswith(prefix):
        raise Invalid("invalid_diff_path")
    return safe_path(value[len(prefix):])


@dataclass
class Change:
    old: str | None
    new: str | None
    hunks: list = field(default_factory=list)
    rename: bool = False
    creation: bool = False
    deletion: bool = False


HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?")


def parse_patch(patch):
    # split on LF only. Unicode line separators are valid source characters.
    lines = patch.replace("\r\n", "\n").split("\n")
    changes = []
    i = 0
    while i < len(lines):
        if not lines[i]:
            i += 1
            continue
        change = None
        git_paths = None
        if lines[i].startswith("diff --git "):
            git_paths = re.fullmatch(r"diff --git a/(.+) b/(.+)", lines[i])
            if not git_paths:
                raise Invalid("unsupported_git_header")
            git_old, git_new = map(safe_path, git_paths.groups())
            meta = []
            i += 1
            while i < len(lines) and not lines[i].startswith(("--- ", "diff --git ")):
                if lines[i]:
                    meta.append(lines[i])
                i += 1
            rename_from = [safe_path(s[12:]) for s in meta if s.startswith("rename from ")]
            rename_to = [safe_path(s[10:]) for s in meta if s.startswith("rename to ")]
            if len(rename_from) != len(rename_to) or len(rename_from) > 1:
                raise Invalid("incomplete_rename")
            if any(not s.startswith(("index ", "new file mode ", "deleted file mode ",
                                     "similarity index ", "rename from ", "rename to ",
                                     "old mode ", "new mode ")) for s in meta):
                raise Invalid("unsupported_git_metadata_or_binary")
            if any(s.split()[-1] in {"120000", "160000"} for s in meta):
                raise Invalid("symlink_or_submodule")
            if rename_from:
                change = Change(rename_from[0], rename_to[0], rename=True)
                if (change.old, change.new) != (git_old, git_new):
                    raise Invalid("rename_header_mismatch")
            elif any(s.startswith("new file mode ") for s in meta):
                change = Change(None, git_new, creation=True)
            elif any(s.startswith("deleted file mode ") for s in meta):
                change = Change(git_old, None, deletion=True)
            if i == len(lines) or not lines[i].startswith("--- "):
                if not change:
                    raise Invalid("unsupported_metadata_only_change")
                changes.append(change)
                continue
        if i + 1 >= len(lines) or not lines[i].startswith("--- ") or not lines[i+1].startswith("+++ "):
            raise Invalid("missing_file_headers")
        old, new = header_path(lines[i], "a/"), header_path(lines[i+1], "b/")
        if git_paths and ((old and old != git_old) or (new and new != git_new)):
            raise Invalid("git_header_mismatch")
        if change and (old, new) != (change.old, change.new):
            raise Invalid("git_header_mismatch")
        if old is None and new is None:
            raise Invalid("empty_paths")
        if old and new and old != new and not change:
            raise Invalid("ambiguous_path_change")
        change = change or Change(old, new, creation=old is None, deletion=new is None)
        i += 2
        while i < len(lines) and lines[i].startswith("@@"):
            match = HUNK.fullmatch(lines[i])
            if not match:
                raise Invalid("malformed_hunk_header")
            a, n, b, m = (int(x) if x is not None else 1 for x in match.groups())
            if (n and not a) or (m and not b):
                raise Invalid("zero_line_number")
            i += 1
            body = []
            old_count = new_count = 0
            while old_count < n or new_count < m:
                if i >= len(lines) or not lines[i] or lines[i][0] not in " +-":
                    raise Invalid("truncated_hunk")
                kind, value = lines[i][0], lines[i][1:]
                old_count += kind != "+"
                new_count += kind != "-"
                if old_count > n or new_count > m:
                    raise Invalid("hunk_count_mismatch")
                body.append((kind, value))
                i += 1
                if i < len(lines) and lines[i] == "\\ No newline at end of file":
                    i += 1
            change.hunks.append((a - bool(n), n, b - bool(m), m, body))
        if not change.hunks and not change.rename:
            raise Invalid("missing_hunks")
        changes.append(change)
    if not changes:
        raise Invalid("empty_patch")
    return changes


def owners(path, source, length):
    if not path.endswith(".py"):
        return [None] * length
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return [None] * length
    module = ".".join(PurePosixPath(path).with_suffix("").parts)
    if module.endswith(".__init__"):
        module = module[:-9]
    result = [module + ".<module>"] * length

    def visit(node, scope):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope += "." + node.name
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            result[first-1:node.end_lineno] = [scope] * (node.end_lineno - first + 1)
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, module)
    return result


def compile_change(change, files):
    old, new = change.old, change.new
    source = files.get(old)
    # Some supplied diffs use a/path and b/path even for an absent old file.
    new_file = change.creation or (
        old == new and source is None and len(change.hunks) == 1 and change.hunks[0][:2] == (0, 0))
    if new_file or change.rename:
        if files.get(new) is not None:
            raise Invalid("destination_exists")
    if not new_file and source is None:
        raise Invalid("old_path_missing")
    if new_file:
        old = None
    source = source or ""
    lines = source.split("\n")
    if lines[-1] == "":
        lines.pop()
    symbols = owners(old or "", source, len(lines))
    targets = []

    def add(op, symbol=None, span=None, anchor=None):
        targets.append(dict(old_path=old, new_path=new, operation=op, symbol=symbol,
                            symbol_mask=symbol is not None, old_span=span, insertion_anchor=anchor))

    last_end = delta = removed = 0
    for start, n, new_start, m, body in change.hunks:
        if start < last_end or start+n > len(lines) or new_start != start+delta:
            raise Invalid("hunk_coordinate_mismatch")
        last_end, delta = start+n, delta+m-n
        cursor = start
        for context, group in itertools.groupby(body, key=lambda row: row[0] == " "):
            run = list(group)
            before = [s for kind, s in run if kind != "+"]
            if lines[cursor:cursor+len(before)] != before:
                raise Invalid("old_source_mismatch")
            stop = cursor + len(before)
            if not context:
                removed += len(before)
            if not context and not (new_file or change.deletion):
                if before:
                    op = "replace" if any(k == "+" for k, _ in run) else "delete"
                    for sym, positions in itertools.groupby(range(cursor, stop), key=symbols.__getitem__):
                        indexes = list(positions)
                        add(op, sym, [indexes[0]+1, indexes[-1]+1])
                else:
                    adjacent = set(symbols[max(0,cursor-1):cursor+1])
                    # At BOF/EOF a neighboring function need not own the insertion.
                    sym = symbols[cursor] if 0 < cursor < len(lines) and len(adjacent) == 1 else None
                    add("insert", sym, anchor=cursor)
            cursor = stop
    if lines and len(lines)+delta == 0 and not (change.deletion or change.rename):
        # A plain a/path -> b/path diff cannot distinguish removal from truncation.
        raise Invalid("ambiguous_full_file_removal")
    if new_file:
        add("new_file")
    if change.deletion:
        if removed != len(lines) or len(lines)+delta:
            raise Invalid("incomplete_file_deletion")
        add("delete_file")
    if change.rename:
        add("rename")
    return targets
