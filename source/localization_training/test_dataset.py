"""Run with python -m unittest -v test_dataset from this directory."""
import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

from build_dataset import build, public_record, split_plan
from labels import Invalid, compile_change, parse_patch
from snapshots import archive_files, checkout_files, digest_file


SOURCE = "@deco\nclass C:\n    def m(self):\n        return 1\n\nvalue = 3\n"
REPLACE = "--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -3,2 +3,3 @@\n     def m(self):\n-        return 1\n+        thing = 2\n+        return thing\n"
SHA = "1"*40


def compile_text(patch, files):
    return [t for c in parse_patch(patch) for t in compile_change(c, files)]


def task(name="unit_1", repo="acme/unit"):
    return dict(instance_id=name, repo=repo, base_commit=SHA,
                problem_statement="Update return value\n\nPR solution with secret", patch=REPLACE,
                test_patch="PRIVATE_TEST_SENTINEL", hints_text="HIDDEN_HINT")


def archive(path, entries, sha=SHA, prefix=""):
    with tarfile.open(path,"w:gz",format=tarfile.PAX_FORMAT,
                      pax_headers={"comment":sha} if sha else {}) as tf:
        for name, text in entries.items():
            data = text.encode()
            info = tarfile.TarInfo(prefix+name)
            info.size = len(data)
            tf.addfile(info,io.BytesIO(data))


class Labels(unittest.TestCase):
    def test_replace_and_qualified_symbol(self):
        target, = compile_text(REPLACE,{"pkg/a.py":SOURCE})
        self.assertEqual((target["operation"],target["old_span"],target["symbol"]),
                         ("replace",[4,4],"pkg.a.C.m"))

    def test_multi_symbol_and_files(self):
        patch = "--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1,4 +1 @@\n-@deco\n-class C:\n-    def m(self):\n-        return 1\n+other = 2\n--- a/x.txt\n+++ b/x.txt\n@@ -1 +0,0 @@\n-old\n"
        result = compile_text(patch,{"pkg/a.py":SOURCE,"x.txt":"old\nkeep\n"})
        self.assertEqual([(x["operation"],x["old_span"],x["symbol"]) for x in result],
                         [("replace",[1,2],"pkg.a.C"),("replace",[3,4],"pkg.a.C.m"),("delete",[1,1],None)])

    def test_insertion_boundaries_and_offsets(self):
        diff = "--- a/a.py\n+++ b/a.py\n@@ -0,0 +1 @@\n+x = 0\n@@ -3,0 +5 @@\n+    more()\n@@ -4,0 +7 @@\n+extra()\n"
        rows = compile_text(diff,{"a.py":"global_var = 1\ndef f():\n    x()\n    y()\n"})
        self.assertEqual([(t["insertion_anchor"],t["symbol"]) for t in rows],[(0,None),(3,"a.f"),(4,None)])

    def test_new_file_and_empty_existing_file(self):
        diff = "--- a/a.py\n+++ b/a.py\n@@ -0,0 +1 @@\n+x = 1\n"
        for files,op in [({},"new_file"),({"a.py":""},"insert")]:
            self.assertEqual(compile_text(diff,files)[0]["operation"],op)
        explicit = diff.replace("--- a/a.py","--- /dev/null")
        self.assertIsNone(compile_text(explicit,{})[0]["old_path"])
        with self.assertRaises(Invalid):
            compile_text(explicit,{"a.py":""})

    def test_delete_file_and_empty_git_file(self):
        patch = "--- a/x\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n"
        self.assertEqual(compile_text(patch,{"x":"old"})[0]["operation"],"delete_file")
        with self.assertRaises(Invalid):
            compile_text(patch,{"x":"old\nextra"})
        patch = "diff --git a/x b/x\nnew file mode 100644\nindex 0000000..e69de29\n"
        self.assertEqual(compile_text(patch,{})[0]["operation"],"new_file")

    def test_pure_and_edited_rename(self):
        diff = "diff --git a/a.py b/b.py\nsimilarity index 80%\nrename from a.py\nrename to b.py\n"
        files = {"a.py":"a = 1\n"}
        row, = compile_text(diff,files)
        self.assertEqual((row["operation"],row["old_path"],row["new_path"]),("rename","a.py","b.py"))
        result = compile_text(diff+"--- a/a.py\n+++ b/b.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n",files)
        self.assertEqual([t["operation"] for t in result],["replace","rename"])
        self.assertEqual(result[0]["symbol"],"a.<module>")

    def test_reject_corrupt_data(self):
        for diff in (REPLACE.replace("-3,2","-8,2"), REPLACE.replace("+3,3","+4,3"),
                     REPLACE.replace("return 1","return 5"), REPLACE.replace("pkg/a.py","../evil"),
                     REPLACE.replace("+3,3","+3,10"), "diff --git a/x b/x\nGIT binary patch"):
            with self.subTest(diff=diff), self.assertRaises(Invalid):
                compile_text(diff,{"pkg/a.py":SOURCE})

    def test_private_changes_do_not_change_public_issue(self):
        a = task()
        b = dict(a,patch="OTHER",test_patch="OTHER",hints_text="OTHER")
        self.assertEqual(public_record(a),public_record(b))
        self.assertEqual(public_record(a)["problem_statement"],"Update return value")

    def test_problem_section_and_masked_symbol_boundary(self):
        a = dict(task(),problem_statement="Form order\n\n**Problem**\nOrder changes the response.\n## Solution\nprivate fix")
        self.assertEqual(public_record(a)["problem_statement"],"Form order\n\n**Problem**\nOrder changes the response.")
        patch = "--- a/x.py\n+++ b/x.py\n@@ -2,0 +3 @@\n+# note\n"
        target, = compile_text(patch,{"x.py":"def a():\n    pass\ndef b():\n    pass\n"})
        self.assertFalse(target["symbol_mask"])

    def test_ambiguous_removal(self):
        with self.assertRaisesRegex(Invalid,"ambiguous_full_file_removal"):
            compile_text("--- a/x\n+++ b/x\n@@ -1 +0,0 @@\n-old",{"x":"old\n"})


class Build(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_archive_identity_and_context(self):
        path = self.root/"unit_1.tgz"
        archive(path,{"pkg/a.py":SOURCE,".git/HEAD":"ref: refs/heads/main\n",
                      ".git/packed-refs":SHA+" refs/heads/main\n"},sha=None,prefix="tree/")
        files,method = archive_files(path,SHA,{"pkg/a.py"})
        self.assertEqual(files,{"pkg/a.py":SOURCE})
        self.assertEqual(method,"archive_commit_metadata")
        with self.assertRaisesRegex(Invalid,"mismatch"):
            archive_files(path,"2"*40,{"pkg/a.py"})

    def test_task_named_archive_with_different_commit(self):
        path = self.root/"unit_1.tgz"
        archive(path,{"pkg/a.py":SOURCE},sha="2"*40)
        files, method = archive_files(path,SHA,{"pkg/a.py"},task_id="unit_1")
        self.assertTrue(method.startswith("task_named_archive_commit_differs:"))
        self.assertEqual(compile_text(REPLACE,files)[0]["old_span"],[4,4])
        with self.assertRaises(Invalid):
            compile_text(REPLACE.replace("return 1","return 9"),files)
        with self.assertRaises(Invalid):
            archive_files(path,SHA,{"pkg/a.py"},task_id="unit_2")

    def test_unknown_archive_and_independent_pin(self):
        path = self.root/"unit_1.tgz"
        archive(path,{"pkg/a.py":SOURCE},sha=None)
        with self.assertRaisesRegex(Invalid,"identity_unknown"):
            archive_files(path,SHA,{"pkg/a.py"})
        pin = {"base_commit":SHA,"sha256":digest_file(path)}
        self.assertEqual(archive_files(path,SHA,{"pkg/a.py"},pin)[1],"pinned_archive_digest")

    def test_git_directory_uses_committed_blobs(self):
        def git(*args):
            return subprocess.check_output(["git","-C",str(self.root),*args],text=True).strip()
        git("init","-q")
        p = self.root/"a.py"
        p.write_text("foo = 1\n")
        git("add","a.py")
        git("-c","user.name=Test","-c","user.email=a@invalid","-c","commit.gpgsign=false","commit","-qm","base")
        sha = git("rev-parse","HEAD")
        p.write_text("foo = 99\n")
        self.assertEqual(checkout_files(self.root,sha,{"a.py"})[0],{"a.py":"foo = 1\n"})

    def test_end_to_end_cache_and_accounting(self):
        inputs = self.root/"input"
        (inputs/"snapshots").mkdir(parents=True)
        rows = [task(),dict(task("unit_2"),patch=""), task("unit_3")]
        (inputs/"tasks.jsonl").write_text("\n".join(map(json.dumps,rows)))
        archive(inputs/"snapshots/unit_1.tgz",{"pkg/a.py":SOURCE})
        def run(name):
            return build(inputs,self.root/name,self.root/"cache")
        first = run("one")
        self.assertEqual(first["excluded"],{"unlabeled":1,"snapshot_missing":1})
        self.assertEqual(first["eligible"]["train"],1)
        self.assertEqual(first,run("two"))
        self.assertEqual(len(list((self.root/"cache").glob("*.json"))),1)
        for p in (self.root/"one").rglob("*"):
            if p.is_file():
                self.assertEqual(p.read_bytes(),(self.root/"two"/p.relative_to(self.root/"one")).read_bytes())
        public = (self.root/"one/public/tasks.jsonl").read_text()
        self.assertNotIn("secret",public)
        self.assertNotIn("patch",public)
        self.assertNotIn("pkg/a.py",public)
        with self.assertRaises(FileExistsError):
            run("one")

    def test_hold_out_repos_and_cross_split_duplicate(self):
        rows = [task(),task("other_2","psf/requests")]
        splits,blocked,flags = split_plan(rows,"psf/requests","Textualize/rich")
        self.assertEqual(splits,{"unit_1":"train","other_2":"validation"})
        self.assertEqual(blocked,set(splits))
        self.assertEqual(len(flags),1)


if __name__ == "__main__":
    unittest.main()
