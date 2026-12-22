"""双栏规划窗口入口。"""
from rcpp_core.execution_journal import run_directory
from .session import check_options


def launch(argv, args, root):
    if args:
        check_options(args)
        if args.run_id:
            run_directory(args.run_id)
            folder = root / args.run_id
            observing = args.group == "replay" or getattr(args, "command", None) == "watch"
            if observing and not (folder / "events.sqlite").exists():
                raise ValueError("No recorded events for this run.")
    from .window import TerminalWindow
    app = TerminalWindow(root, argv, args)
    app.run()
    if app.folder:
        print(f"run_id={app.folder.name}")
    return 0
