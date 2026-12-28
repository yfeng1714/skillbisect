"""Command line interface."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import __version__
from .bisect import bisect, max_steps
from .prompts import rewrite
from .report import card, summarize, text
from .runner import Runner, compare, paired_jobs
from .skills import Unit, check_loaded, discover, find_claude, probe, settings_for
from .stats import MIN_TASKS
from .tasks import BROKEN, Config, Store, candidates, detect_test_command, issue_text, validate
from .util import SkillbisectError, git, write_json

AA_REPS, CONFIRM_REPS = 1000, 2000  # repeat numbers that `run` never uses, so these runs are always fresh
THIN = 120  # characters; about one sentence
GIVE_UP = 8  # commits to try before blaming the test command


def inventory(args, store_repo: Path):
    claude = find_claude(args.claude)
    result = probe(claude, store_repo)
    units, bundled = discover(store_repo, result)
    for e in result["init"].get("plugin_errors") or []:
        print(
            f"WARNING: {e.get('plugin', 'a plugin')} does not load in a copy of this repo, so it is NOT tested. "
            "Plugins installed with --scope project or local are tied to one folder; install with --scope user.",
            file=sys.stderr,
        )
    return claude, result, units, bundled


def cmd_list(args) -> None:
    repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel", check=False).strip() or Path.cwd())
    claude, result, units, bundled = inventory(args, repo)
    if args.json:
        print(json.dumps({"version": result["version"], "units": [vars(u) for u in units], "bundled": bundled}))
        return
    print(f"Claude Code {result['version']}. Read from what it sends, without calling a model.\n")
    if units:
        wide = max(len(u.key) for u in units)
        print(f"{'':{wide}}  kind      skills  listing sent with every request")
        for u in units:
            note = f"  ({len(u.hidden)} not shown to the model)" if u.hidden else ""
            print(f"{u.key:{wide}}  {u.kind:8}  {len(u.skills):>6}  ~{u.chars // 4} tokens{note}")
        print(
            f"\nTotal: {len(units)} to test, ~{sum(u.chars for u in units) // 4} tokens per request "
            "(estimated at 4 characters per token)."
        )
    else:
        print("No skills of your own are installed here.")
    print(f"Left alone: {len(bundled)} skills that come with Claude Code.")
    off = probe(claude, repo, settings_for(units, frozenset()))
    problem = check_loaded(units, frozenset(), off["skills"])
    print(f"Switching off: {'BROKEN, ' + problem if problem else 'works, checked on this machine.'}")


def cmd_pick(args) -> None:
    store = Store(Path.cwd())
    template = args.test or detect_test_command(store.repo)
    if not template:
        raise SkillbisectError(
            "Could not guess how to run your tests. Pass --test, for example --test 'python -m pytest -q {files}'"
        )
    config = Config(template, args.setup, args.test_timeout)
    store.create()
    store.save_config(config)
    print(
        f"Tests run with: {template}\nLooking for {args.count} usable fixes in the last {args.scan} commits. "
        "Each is checked by running its tests; no model is called.\n"
    )
    have = {t.commit for t in store.tasks()}
    kept, looked, broken = len(have), 0, 0
    pool = ThreadPoolExecutor(args.jobs)
    source = (c for c in candidates(store.repo, args.scan, args.max_lines, args.min_lines) if c[0].commit not in have)
    try:
        while kept < args.count:
            batch = [c for _, c in zip(range(min(args.jobs, args.count - kept)), source, strict=False)]
            if broken == looked >= GIVE_UP:
                raise SkillbisectError(
                    f"The first {looked} fixes all failed their own tests, so the test command probably does not work "
                    "in a fresh copy of the repo. Files that git does not track are missing there. Install or "
                    "generate them with --setup, or correct --test."
                )
            if not batch:
                break
            for (task, prompt), why in zip(
                batch, pool.map(lambda c: _validate(store, c[0], config), batch), strict=True
            ):
                looked += 1
                print(f"  {'skip' if why else 'KEEP'} {task.id} {task.subject}" + (f"\n       {why}" if why else ""))
                broken += bool(why and why.startswith(BROKEN))
                if why:
                    continue
                if args.issues:
                    prompt = issue_text(store.repo, git(store.repo, "log", "-1", "--format=%B", task.commit)) or prompt
                store.add(task, prompt)
                kept += 1
                if len(prompt) < THIN:
                    print("       Thin prompt: say what is wrong and what should happen instead.")
    finally:
        pool.shutdown(cancel_futures=True)
    print(f"\n{kept} tasks ready in {store.root / 'tasks'} (checked {looked} new commits).")
    if kept < MIN_TASKS:
        print(f"That is below the {MIN_TASKS} needed for a verdict. Try a larger --scan or --max-lines.")
    if kept:
        print(
            "Now read each prompt.md. It is all the agent gets. "
            "`skillbisect prompts` can rewrite the thin ones. Take the answer out of "
            "the ones that give it away. Delete a task's folder to drop it."
        )


def _validate(store: Store, task, config: Config) -> str | None:
    try:
        return validate(store, task, config)
    except SkillbisectError as e:
        return str(e).strip().splitlines()[-1][:200]


def cmd_prompts(args) -> None:
    store = Store(Path.cwd())
    claude = find_claude(args.claude)
    folder = store.root / "tasks"
    todo = [
        t
        for t in store.tasks()
        if not (folder / t.id / "original.md").exists() and (args.all or len(store.prompt(t)) < THIN)
    ]
    if not todo:
        print("No thin prompts to rewrite. Use --all to rewrite the others too.")
        return
    print(
        f"Rewriting {len(todo)} prompts with {args.model}, at most ${args.cap:.2f} each. The model sees the fix and "
        "its tests, so check that the answer does not leak into the prompt."
    )
    if not args.yes:
        if not sys.stdin.isatty():
            raise SkillbisectError("Add --yes to start without a prompt.")
        if input("Start? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("Nothing was run.")
    total = 0.0
    with ThreadPoolExecutor(args.jobs) as pool:
        for t, (text_, cost) in zip(
            todo, pool.map(lambda t: rewrite(store, t, claude, args.model, args.cap), todo), strict=True
        ):
            d = folder / t.id
            (d / "original.md").write_text((d / "prompt.md").read_text())
            (d / "prompt.md").write_text(text_ + "\n")
            total += cost
            print(f"  {t.id} {t.subject}")
    print(f"\nDone, ${total:.2f}. Originals are kept as original.md. Read the new ones before you run.")


def prepare(args):
    store = Store(Path.cwd())
    config, tasks = store.config, store.tasks()
    if not tasks:
        raise SkillbisectError("No tasks here yet. Run `skillbisect pick` first.")
    claude, result, units, _ = inventory(args, store.repo)
    units = [u for u in units if len(u.hidden) < len(u.skills)]  # the rest cannot affect an unattended run
    if not units:
        raise SkillbisectError("No skills of your own are visible to Claude here, so there is nothing to test.")
    off = probe(claude, store.repo, settings_for(units, frozenset()))
    if problem := check_loaded(units, frozenset(), off["skills"]):
        raise SkillbisectError(f"Switching skills off does not work with this Claude Code: {problem}")
    runner = Runner(
        store,
        config,
        claude,
        result["version"],
        units,
        args.model,
        args.cap,
        args.budget,
        args.jobs,
        args.timeout,
        args.allow,
    )
    return store, tasks, select(units, args.only), runner


def select(units: list[Unit], only: list[str]) -> list[Unit]:
    """The units under test. Everything else stays off in both arms."""
    if not only:
        return units
    if unknown := set(only) - {u.key for u in units}:
        known = ", ".join(sorted(u.key for u in units))
        raise SkillbisectError(f"--only {sorted(unknown)[0]}: no such skill or plugin here. Known: {known}")
    chosen = [u for u in units if u.key in only]
    print(f"Testing {', '.join(u.key for u in chosen)}. The other {len(units) - len(chosen)} stay off in both arms.")
    return chosen


def confirm(args, planned: int, note: str = "") -> None:
    worst = min(args.budget, planned * args.cap)
    print(
        f"Up to {planned} new agent runs with {args.model}, at most ${worst:.2f} "
        f"(${args.cap:.2f} per run, ${args.budget:.2f} in total).{note}"
    )
    print("On a subscription this uses your quota; the dollar figures are Claude Code's own estimates.")
    print("The agent edits files and runs your tests on this machine. A copied folder is not a sandbox.")
    if args.dry_run:
        raise SystemExit(0)
    if args.yes or not planned:
        return
    if not sys.stdin.isatty():
        raise SkillbisectError("Add --yes to start without a prompt.")
    if input("Start? [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("Nothing was run.")


def save(store: Store, summary: dict) -> None:
    write_json(store.root / "results" / f"{summary['kind']}-{time.strftime('%Y%m%d-%H%M%S')}.json", summary)
    write_json(store.root / "last.json", summary)
    print("\n" + text(summary))


def meta(kind: str, args, runner: Runner, units: list[Unit], **extra) -> dict:
    return {
        "ours": [n for u in runner.units for n in u.skills],
        "kind": kind,
        "reps": args.reps,
        "model": args.model,
        "version": runner.version,
        "units": len(units),
        "date": time.strftime("%Y-%m-%d"),
        **extra,
    }


def cmd_run(args) -> None:
    store, tasks, units, runner = prepare(args)
    every, none = frozenset(u.key for u in units), frozenset()
    a = none if args.aa else every
    reps_a = range(AA_REPS, AA_REPS + args.reps) if args.aa else range(args.reps)
    planned = len(runner.missing(paired_jobs(tasks, a, none, reps_a, range(args.reps))))
    print(f"{len(tasks)} tasks, {len(units)} skills or plugins, {args.reps} run(s) per task and arm.")
    if len(tasks) < MIN_TASKS:
        print(f"Fewer than {MIN_TASKS} tasks: this can test the setup but cannot give a verdict.")
    confirm(args, planned)
    pairs = compare(runner, tasks, a, none, reps_a, range(args.reps))
    names = ("off, first", "off, second") if args.aa else ("skills on", "skills off")
    save(store, summarize(pairs, *names, meta("aa" if args.aa else "run", args, runner, units)))


def cmd_bisect(args) -> None:
    store, tasks, units, runner = prepare(args)
    if len(units) < 2:
        raise SkillbisectError("Only one skill or plugin is installed, so `run` already answers the question.")
    last = json.loads((store.root / "last.json").read_text()) if (store.root / "last.json").exists() else {}
    metric = args.metric or ("cost" if last.get("verdict") == "none" and last["cost"]["clear"] else "pass")
    if not args.force:
        shown = last.get("kind") == "run" and last["model"] == args.model and last[metric]["clear"]
        worse = shown and (last["cost"]["mean"] > 0 if metric == "cost" else last["pass"]["mean"] < 0)
        if not worse:
            raise SkillbisectError(
                "The last `run` did not show that your skills do harm, so there is nothing to track "
                "down: bisecting noise only finds noise. Use --force to do it anyway."
            )
    if len(tasks) < MIN_TASKS + 2:
        raise SkillbisectError(
            f"Bisecting needs at least {MIN_TASKS + 2} tasks: some to search with, and {MIN_TASKS} "
            "others to confirm on. Pick more tasks."
        )
    shuffled = random.Random(0).sample(tasks, len(tasks))
    fresh = shuffled[: max(MIN_TASKS, len(tasks) * 2 // 3)]
    search = shuffled[len(fresh) :]
    every, none, reps = frozenset(u.key for u in units), frozenset(), range(args.reps)
    confirm_reps = max(args.reps, 3)
    planned = args.reps * len(search) * (1 + max_steps(len(units))) + confirm_reps * 2 * len(fresh)
    print(
        f"Searching {len(units)} skills or plugins by {metric} on {len(search)} tasks, then confirming on "
        f"{len(fresh)} others."
    )
    confirm(args, planned, " More if several skills are to blame.")

    def harm(on: frozenset[str]) -> float:
        print(f"\nOnly these on: {', '.join(sorted(on))}")
        pairs = compare(runner, search, on, none, reps, reps)
        diffs = [
            p.cost_diff if metric == "cost" else -p.pass_diff
            for p in pairs
            if metric != "cost" or p.cost_diff is not None
        ]
        return sum(diffs) / len(diffs) if diffs else 0.0

    # Plugins and skills keep a fixed random order, so neighbours are not related by size or name.
    keys = random.Random(1).sample(sorted(every), len(every))
    found = bisect(keys, harm)
    if not found.suspects:
        print(
            "\nThe harm did not show up on the search tasks, so there are no suspects. More tasks or --reps may help."
        )
        return
    suspects = sorted(k for group in found.suspects for k in group)
    print("\nSuspects: " + "; ".join(" + ".join(g) for g in found.suspects))
    if set(suspects) == every:
        print(
            "No half of the set was bad enough on its own. The cause may be a combination, the total size of the "
            "listing, or noise."
        )
        return
    print("Confirming on tasks the search never saw.")
    first = range(CONFIRM_REPS, CONFIRM_REPS + confirm_reps)
    pairs = compare(runner, fresh, every, every - frozenset(suspects), first, first)
    save(
        store,
        summarize(
            pairs,
            "all on",
            "without suspects",
            meta("confirm", args, runner, units, reps=confirm_reps, metric=metric, suspects=found.suspects),
        ),
    )
    print("\nSuspects: " + "; ".join(" + ".join(g) for g in found.suspects))


def cmd_report(args) -> None:
    store = Store(Path.cwd())
    f = store.root / "last.json"
    if not f.exists():
        raise SkillbisectError("Nothing to report yet. Run `skillbisect run` first.")
    s = json.loads(f.read_text())
    if args.svg:
        Path(args.svg).write_text(card(s))
        print(f"Wrote {args.svg}. It contains no task, path, or skill names.")
    else:
        print(json.dumps(s, indent=1, ensure_ascii=False) if args.json else text(s))


def nonnegative_dollars(value: str) -> float:
    amount = float(value)
    if not math.isfinite(amount) or amount < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative dollar amount")
    return amount


def positive_dollars(value: str) -> float:
    amount = nonnegative_dollars(value)
    if amount == 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return amount


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="skillbisect", description="Find out which of your installed agent skills to keep, using your own repo."
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, func, help):
        c = sub.add_parser(name, help=help, description=help)
        c.set_defaults(func=func)
        return c

    def claude(c):
        c.add_argument("--claude", metavar="PATH", help="Claude Code executable (or set SKILLBISECT_CLAUDE)")

    c = command("list", cmd_list, "show what your skills add to every request (free, no login needed)")
    claude(c)
    c.add_argument("--json", action="store_true")

    c = command("pick", cmd_pick, "turn past fixes into tasks (free, runs your tests)")
    c.add_argument("--test", metavar="CMD", help="test command; {files} and {dirs} are filled in per task")
    c.add_argument("--setup", metavar="CMD", default="", help="run in every fresh copy first, such as 'npm ci'")
    c.add_argument("--count", type=int, default=12, help="how many tasks to collect (default 12)")
    c.add_argument("--scan", type=int, default=300, help="how many commits to look through (default 300)")
    c.add_argument("--min-lines", type=int, default=0, help="skip fixes with fewer source lines, for harder tasks")
    c.add_argument("--max-lines", type=int, default=200, help="skip fixes with more source lines (default 200)")
    c.add_argument("--test-timeout", type=int, default=600, metavar="SEC")
    c.add_argument("--issues", action="store_true", help="use the linked GitHub issue as the prompt, through gh")
    c.add_argument("-j", "--jobs", type=int, default=2)

    c = command("prompts", cmd_prompts, "rewrite thin prompts into proper bug reports (uses a model)")
    claude(c)
    c.add_argument("--all", action="store_true", help="rewrite every prompt, not just the thin ones")
    c.add_argument("--model", default="sonnet")
    c.add_argument("--cap", type=positive_dollars, default=0.5, metavar="USD", help="limit per prompt (default 0.5)")
    c.add_argument("-j", "--jobs", type=int, default=2)
    c.add_argument("-y", "--yes", action="store_true", help="do not ask before starting")

    def spending(c):
        claude(c)
        c.add_argument(
            "--only",
            action="append",
            default=[],
            metavar="NAME",
            help="test just this skill or plugin@marketplace, with all others off; repeatable",
        )
        c.add_argument("--model", default="sonnet")
        c.add_argument("--reps", type=int, default=1, help="runs per task and arm (default 1)")
        c.add_argument("--cap", type=positive_dollars, default=1.0, metavar="USD", help="limit per run (default 1)")
        c.add_argument(
            "--budget",
            type=nonnegative_dollars,
            default=10.0,
            metavar="USD",
            help="limit for this command (default 10)",
        )
        c.add_argument("--timeout", type=int, default=1200, metavar="SEC", help="limit per run (default 1200)")
        c.add_argument(
            "--allow",
            action="append",
            default=[],
            metavar="RULE",
            help="extra permission rule for the agent, such as 'Bash(make *)'",
        )
        c.add_argument("-j", "--jobs", type=int, default=2, help="runs at the same time (default 2)")
        c.add_argument("-y", "--yes", action="store_true", help="do not ask before starting")
        c.add_argument("--dry-run", action="store_true", help="show the plan and stop")

    c = command("run", cmd_run, "compare all your skills on against all off")
    spending(c)
    c.add_argument("--aa", action="store_true", help="self-check: compare all off with all off")

    c = command("bisect", cmd_bisect, "find which skills do the harm")
    spending(c)
    c.add_argument("--metric", choices=["pass", "cost"], help="default: whichever the last run showed")
    c.add_argument("--force", action="store_true", help="bisect even if the last run showed no harm")

    c = command("report", cmd_report, "show the last result again")
    c.add_argument("--json", action="store_true")
    c.add_argument("--svg", metavar="FILE", help="write a card you can share")
    return p


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # show progress when piped to a file
    args = parser().parse_args(argv)
    for name in ("reps", "jobs", "count"):
        if getattr(args, name, 1) < 1:
            sys.exit(f"--{name} must be at least 1")
    try:
        args.func(args)
    except SkillbisectError as e:
        sys.exit(f"skillbisect: {e}")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Finished runs are saved; run the same command again to continue.")
