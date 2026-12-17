"""Typing regression tests: the public API's checker-time guarantees.

tests/typing/good_usage.py must type-check clean, and every line in
tests/typing/bad_usage.py tagged with an expect-error comment must produce an
error (with no errors on untagged lines). This pins the promises the SDK makes
to IDE/agent users: fallback-driven inference, experiment result inference,
callback signature checking, kwargs typo detection, and the public API surface.

Always runs under mypy. Also runs under pyright when a `pyright` executable is
available (the CI pyright job installs one; locally `npm i -g pyright`).
"""

import json
import os
import re
import shutil
import subprocess
import sys
from typing import Dict, Set

import pytest

from growthbook.codegen import generate

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPING_DIR = os.path.join(REPO_ROOT, "tests", "typing")
GOOD = os.path.join(TYPING_DIR, "good_usage.py")
BAD = os.path.join(TYPING_DIR, "bad_usage.py")

PYRIGHT = shutil.which("pyright")

EXPECT_TAG = "# expect-error"


def tagged_lines(path: str) -> Set[int]:
    with open(path, encoding="utf-8") as f:
        return {i for i, line in enumerate(f, 1) if EXPECT_TAG in line}


def mypy_error_lines(*paths: str, cwd: str = REPO_ROOT) -> Dict[str, Set[int]]:
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--no-error-summary", *paths],
        capture_output=True,
        text=True,
        cwd=cwd,
        env={**os.environ, "MYPYPATH": REPO_ROOT},
    )
    errors: Dict[str, Set[int]] = {}
    for m in re.finditer(r"^(.+?):(\d+): error:", result.stdout, re.M):
        errors.setdefault(os.path.basename(m.group(1)), set()).add(int(m.group(2)))
    return errors


def pyright_error_lines(*paths: str, cwd: str = REPO_ROOT) -> Dict[str, Set[int]]:
    assert PYRIGHT is not None
    result = subprocess.run(
        [PYRIGHT, "--outputjson", *paths],
        capture_output=True,
        text=True,
        cwd=cwd,
    )
    errors: Dict[str, Set[int]] = {}
    for diag in json.loads(result.stdout)["generalDiagnostics"]:
        if diag["severity"] == "error":
            name = os.path.basename(diag["file"])
            errors.setdefault(name, set()).add(diag["range"]["start"]["line"] + 1)
    return errors


CHECKERS = ["mypy"] + (["pyright"] if PYRIGHT else [])


def run_checker(checker: str, *paths: str) -> Dict[str, Set[int]]:
    return mypy_error_lines(*paths) if checker == "mypy" else pyright_error_lines(*paths)


@pytest.mark.parametrize("checker", CHECKERS)
class TestPublicAPITyping:
    def test_good_usage_is_clean_and_bad_usage_errors_exactly_on_tags(self, checker):
        errors = run_checker(checker, GOOD, BAD)
        assert errors.get("good_usage.py", set()) == set(), (
            f"{checker}: good_usage.py must be error-free"
        )
        expected = tagged_lines(BAD)
        actual = errors.get("bad_usage.py", set())
        assert actual == expected, (
            f"{checker}: bad_usage.py errors {sorted(actual)} != tagged lines {sorted(expected)}"
        )


class TestRuntimeIntrospection:
    """Annotations must stay resolvable at runtime, not just for checkers."""

    def test_options_type_hints_resolve(self):
        # Regression: PluginLike used to be TYPE_CHECKING-only, so dataclass
        # introspection of Options (pydantic, dacite, ...) raised NameError.
        import typing

        from growthbook import Options

        hints = typing.get_type_hints(Options)
        assert "tracking_plugins" in hints

    def test_growthbook_takes_a_type_argument_at_runtime(self):
        # GrowthBook[AppAttributes] is only for checkers: the client it builds
        # is an ordinary GrowthBook holding the attributes it was given.
        from typing import TypedDict

        from growthbook import GrowthBook

        class AppAttributes(TypedDict):
            id: str
            plan: str

        attributes: AppAttributes = {"id": "1", "plan": "pro"}
        gb = GrowthBook[AppAttributes](
            attributes=attributes,
            features={"limit": {"defaultValue": 1, "rules": [{"condition": {"plan": "pro"}, "force": 2}]}},
        )
        try:
            assert type(gb) is GrowthBook
            assert gb.get_attributes() is attributes
            assert gb.get_feature_value("limit", 0) == 2
            gb.set_attributes({"id": "1", "plan": "free"})
            assert gb.get_feature_value("limit", 0) == 1
        finally:
            gb.destroy()

    def test_growthbook_evaluates_from_any_mapping(self):
        # Evaluation reads dicts only, so the Mapping the signatures accept is
        # copied into one when it isn't a dict already.
        from types import MappingProxyType

        from growthbook import GrowthBook

        gb = GrowthBook(
            attributes=MappingProxyType({"id": "1", "plan": "pro"}),
            features={"limit": {"defaultValue": 1, "rules": [{"condition": {"plan": "pro"}, "force": 2}]}},
        )
        try:
            assert gb.get_feature_value("limit", 0) == 2
            gb.set_attributes(MappingProxyType({"id": "1", "plan": "free"}))
            assert gb.get_feature_value("limit", 0) == 1
            gb.set_attributes(MappingProxyType({"id": "1", "plan": "pro"}))
            assert gb.get_feature_value("limit", 0) == 2
        finally:
            gb.destroy()

    def test_user_context_checker_signature_mirrors_its_fields(self):
        # UserContext declares __init__ a second time, for checkers only, so
        # that attributes can take any mapping. Nothing else may differ from
        # the fields the real, generated __init__ is built from.
        import ast
        import inspect

        from growthbook import common_types

        module = ast.parse(inspect.getsource(common_types))
        cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "UserContext")
        fields = {
            n.target.id: ast.unparse(n.annotation)
            for n in cls.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
        }
        init = next(n for n in ast.walk(cls) if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        declared = {a.arg: ast.unparse(a.annotation) for a in init.args.args[1:] if a.annotation}

        assert list(declared) == list(fields)
        assert declared.pop("attributes") == "Mapping[str, Any]"
        assert fields.pop("attributes") == "Dict[str, Any]"
        assert declared == fields

    @pytest.mark.asyncio
    async def test_user_context_evaluates_from_any_mapping(self):
        from types import MappingProxyType

        from growthbook import GrowthBookClient, UserContext

        user = UserContext(attributes=MappingProxyType({"id": "1", "plan": "pro"}))
        assert type(user.attributes) is dict
        # A dict, which a TypedDict is, is kept as the same object
        attributes = {"id": "1", "plan": "pro"}
        assert UserContext(attributes=attributes).attributes is attributes

        client = GrowthBookClient()
        try:
            await client.set_features(
                {"limit": {"defaultValue": 1, "rules": [{"condition": {"plan": "pro"}, "force": 2}]}}
            )
            assert await client.get_feature_value("limit", 0, user) == 2
        finally:
            await client.close()

    def test_plugin_types_importable_from_root(self):
        from growthbook import GrowthBookPlugin, PluginLike  # noqa: F401


SINGLE_FEATURE_PAYLOAD = {"features": {"only_one": {"defaultValue": True}}}


def _multi_feature_payload():
    with open(
        os.path.join(REPO_ROOT, "tests", "codegen", "sample_features.json"),
        encoding="utf-8",
    ) as f:
        return json.load(f)


class TestGeneratedClientTyping:
    """The generated typed client's strictness, verified under mypy."""

    @pytest.fixture()
    def generated_dir(self, tmp_path):
        (tmp_path / "growthbook_features.py").write_text(
            generate(_multi_feature_payload()), encoding="utf-8"
        )
        return tmp_path

    @pytest.mark.parametrize("checker", CHECKERS)
    @pytest.mark.parametrize(
        "payload_name", ["multi_feature", "single_feature"]
    )
    def test_generated_module_checks_clean(self, tmp_path, checker, payload_name):
        # A one-feature payload is the common small-project case and uses the
        # plain-method (non-overload) code path — both must check clean.
        payload = (
            SINGLE_FEATURE_PAYLOAD
            if payload_name == "single_feature"
            else _multi_feature_payload()
        )
        path = tmp_path / "growthbook_features.py"
        path.write_text(generate(payload), encoding="utf-8")
        errors = run_checker(checker, str(path))
        assert errors == {}, f"{checker}/{payload_name}: {errors}"

    def test_typed_client_strictness(self, generated_dir):
        snippet = generated_dir / "typed_usage.py"
        snippet.write_text(
            "from typing import Optional\n"
            "\n"
            "from growthbook_features import TypedGrowthBook\n"
            "\n"
            "tgb = TypedGrowthBook()\n"
            "ok: str = tgb.get_feature_value('banner_text', 'hi')\n"
            "ok2: bool = tgb.is_on('dark_mode')\n"
            "maybe: Optional[str] = tgb.get_feature_value('banner_text', None)\n"
            "fr_val: Optional[bool] = tgb.eval_feature('dark_mode').value\n"
            "tgb.is_on('buton_color')  " + EXPECT_TAG + "\n"
            "tgb.get_feature_value('max_items', '12')  " + EXPECT_TAG + "\n"
            "bad: str = tgb.get_feature_value('donut_price', 1.0)  " + EXPECT_TAG + "\n"
            "bad2: str = tgb.eval_feature('dark_mode').value  " + EXPECT_TAG + "\n",
            encoding="utf-8",
        )
        errors = mypy_error_lines(str(snippet))
        assert errors.get("typed_usage.py", set()) == tagged_lines(str(snippet))

    @pytest.mark.parametrize("checker", CHECKERS)
    def test_typed_client_takes_an_attributes_type(self, generated_dir, checker):
        # Typed feature keys and typed attributes on one client
        snippet = generated_dir / "typed_attributes_usage.py"
        snippet.write_text(
            "from typing import Any, Dict, Literal, TypedDict\n"
            "\n"
            "from growthbook_features import TypedGrowthBook\n"
            "\n"
            "\n"
            "class AppAttributes(TypedDict):\n"
            "    id: str\n"
            "    plan: Literal['free', 'pro']\n"
            "\n"
            "\n"
            "app = TypedGrowthBook[AppAttributes](attributes={'id': '1', 'plan': 'pro'})\n"
            "app.set_attributes({'id': '1', 'plan': 'free'})\n"
            "plan: Literal['free', 'pro'] = app.get_attributes()['plan']\n"
            "on: bool = app.is_on('dark_mode')\n"
            "app.set_attributes({'id': '1', 'plan': 'premium'})  " + EXPECT_TAG + "\n"
            "app.set_attributes({'id': '1'})  " + EXPECT_TAG + "\n"
            "app.get_attributes()['nope']  " + EXPECT_TAG + "\n"
            "app.is_on('buton_color')  " + EXPECT_TAG + "\n"
            "\n"
            "# Without a type argument, attributes are a plain dict as before\n"
            "loose = TypedGrowthBook(attributes={'id': '1'})\n"
            "loose.set_attributes({'id': 1, 'tags': ['a']})\n"
            "attrs: Dict[str, Any] = loose.get_attributes()\n"
            "loose.is_on('buton_color')  " + EXPECT_TAG + "\n",
            encoding="utf-8",
        )
        if checker == "mypy":
            errors = mypy_error_lines(str(snippet))
        else:
            # pyright resolves growthbook_features from its project directory
            (generated_dir / "pyrightconfig.json").write_text(
                json.dumps({"extraPaths": [REPO_ROOT]}), encoding="utf-8"
            )
            errors = pyright_error_lines(str(snippet), cwd=str(generated_dir))
        assert errors.get("typed_attributes_usage.py", set()) == tagged_lines(str(snippet))

    def test_typed_async_client_strictness(self, generated_dir):
        # Also guards the generated `# type: ignore[override]` lines against
        # silent signature drift: if TypedGrowthBookClient's overloads stop
        # matching the real async signature, these lines change verdicts.
        snippet = generated_dir / "typed_async_usage.py"
        snippet.write_text(
            "from growthbook import UserContext\n"
            "from growthbook_features import TypedGrowthBookClient\n"
            "\n"
            "tgb = TypedGrowthBookClient()\n"
            "ctx = UserContext(attributes={'id': '1'})\n"
            "\n"
            "async def _usage() -> None:\n"
            "    ok: str = await tgb.get_feature_value('banner_text', 'hi', ctx)\n"
            "    ok2: bool = await tgb.is_on('dark_mode', ctx)\n"
            "    await tgb.is_on('buton_color', ctx)  " + EXPECT_TAG + "\n"
            "    await tgb.get_feature_value('max_items', '12', ctx)  " + EXPECT_TAG + "\n"
            "    bad: str = await tgb.get_feature_value('banner_text', 'hi', ctx)  # ok line\n"
            "    await tgb.get_feature_value('banner_text', 'hi')  " + EXPECT_TAG + "\n",
            encoding="utf-8",
        )
        errors = mypy_error_lines(str(snippet))
        assert errors.get("typed_async_usage.py", set()) == tagged_lines(str(snippet))

    def test_single_feature_client_strictness(self, tmp_path):
        """The non-overload code path must enforce the same guarantees."""
        (tmp_path / "growthbook_features.py").write_text(
            generate(SINGLE_FEATURE_PAYLOAD), encoding="utf-8"
        )
        snippet = tmp_path / "typed_usage.py"
        snippet.write_text(
            "from growthbook_features import TypedGrowthBook\n"
            "\n"
            "tgb = TypedGrowthBook()\n"
            "ok: bool = tgb.get_feature_value('only_one', True)\n"
            "tgb.is_on('typo_key')  " + EXPECT_TAG + "\n"
            "tgb.get_feature_value('only_one', 'wrong')  " + EXPECT_TAG + "\n",
            encoding="utf-8",
        )
        errors = mypy_error_lines(str(snippet))
        assert errors.get("typed_usage.py", set()) == tagged_lines(str(snippet))
