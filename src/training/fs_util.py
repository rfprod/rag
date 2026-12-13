from pathlib import Path


def file_exists(file_path: str) -> None:
    """Check that a file exists on disk.

    Returns ``None`` if the file exists.

    Args:
        file_path: Path to the file to check, as a string.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        IsADirectoryError: If ``file_path`` is a directory rather than a file.
    """

    if Path(file_path).is_file():
        return None

    if Path(file_path).is_dir():
        raise IsADirectoryError(f"{file_path} is a directory.")

    raise FileNotFoundError(f"{file_path} not found.")


def directory_exists(dir_path: str, create: bool = False) -> None:
    """Check that a directory exists on disk, optionally creating it.

    Returns None if the directory exists. If it does not exist and ``create``
    is True, the directory is created along with any missing parent
    directories.

    Args:
        dir_path: Path to the directory to check, as a string.
        create: If True, create the directory when it does not exist.
            Defaults to False.

    Raises:
        NotADirectoryError: If ``dir_path`` exists but is a file.
        FileNotFoundError: If ``dir_path`` does not exist and ``create`` is
            False.
    """

    if Path(dir_path).is_dir():
        return None

    if Path(dir_path).is_file():
        raise NotADirectoryError(f"{dir_path} is a file.")

    if create:
        Path.mkdir(Path(dir_path), parents=True)
        return None

    raise FileNotFoundError(f"{dir_path} not found.")


def directory_has_files(directory: str) -> bool:
    """Check whether a directory contains at least one file.

    Only files directly inside the directory are considered. Subdirectories
    are ignored, even if they contain files.

    Args:
        directory: Path to the directory to check. A leading '~' is expanded
            to the user's home directory, and relative paths are resolved
            from the current working directory.

    Returns:
        True if the directory contains at least one file, False if it is
        empty, contains only subdirectories, or is not a valid directory.
    """

    base = Path(directory).expanduser().resolve()

    if not base.is_dir():
        return False

    return any(p.is_file() for p in base.iterdir())


def delete_files_in_directory(directory: str) -> None:
    """Permanently delete all files directly inside a directory.

    Subdirectories and their contents are left untouched. The user is shown
    the files that will be deleted and must type 'yes' to confirm. Deletion
    is permanent and does not use the Recycle Bin or Trash.

    Args:
        directory: Path to the directory whose files should be deleted.
            A leading '~' is expanded to the user's home directory, and
            relative paths are resolved from the current working directory.

    Returns:
        None. Results are printed to the console.

    Notes:
        If the path is not an existing directory, an error is printed and
        nothing is deleted. Files that cannot be removed (for example, due
        to permissions or because they are in use) are reported individually,
        and the function continues with the remaining files.
    """

    base = Path(directory).expanduser().resolve()

    if not base.is_dir():
        print(f"Error: '{base}' is not a valid directory.")
        return

    files = [p for p in base.iterdir() if p.is_file()]
    if not files:
        print("No files to delete.")
        return

    print(f"Found {len(files)} file(s) in {base}:")
    for f in files:
        print(f"  {f.name}")

    confirm = input("\nType 'yes' to permanently delete these files: ").strip().lower()
    if confirm != "yes":
        print("Cancelled. No files were deleted.")
        exit(0)

    deleted = 0
    for f in files:
        try:
            f.unlink()
            deleted += 1
        except OSError as e:
            print(f"Could not delete {f.name}: {e}")

    print(f"Deleted {deleted} of {len(files)} file(s).")


def ask_yes_no(prompt: str, default: bool | None = None) -> bool:
    """Ask the user a yes/no question and return their answer as a boolean.

    Accepts 'y', 'yes', 'n', and 'no' in any letter case. If a default is
    given, pressing Enter with no input returns that default. Otherwise the
    question is repeated until a valid answer is entered.

    Args:
        prompt: The question to display to the user. The function adds
            the [Y/n] or [y/N] hint automatically, so omit it here.
        default: The value to return if the user presses Enter without
            typing anything. Pass True for yes, False for no, or None
            (the default) to require an explicit answer.

    Returns:
        True if the user answered yes, False if they answered no.
    """

    if default is None:
        hint = "[y/n]"
    elif default:
        hint = "[Y/n]"
    else:
        hint = "[y/N]"

    while True:
        answer = input(f"{prompt} {hint} ").strip().lower()

        if answer == "" and default is not None:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False

        print("Please answer 'y' or 'n'.")


def choose_subdirectory(subdirs: list[Path]) -> Path | None:
    """Prompt the user to choose one of the given subdirectories.

    Prints a numbered list of the subdirectory names, then repeatedly asks
    for input until the user enters a valid number or ``q``. Invalid input
    prints an error message and prompts again.

    Args:
        subdirs: Directories to offer, in the order they should be listed.
            Only each directory's name is shown to the user.

    Returns:
        The selected directory from ``subdirs``, or ``None`` if the user
        enters ``q``.

    Note:
        This function reads from standard input and writes to standard
        output, so it blocks until the user responds. If ``subdirs`` is
        empty, no number is valid and the user can only quit with ``q``.
    """

    print()
    for i, d in enumerate(subdirs, start=1):
        print(f"  {i}. {d.name}")

    while True:
        choice = (
            input(f"\nSelect a folder (1-{len(subdirs)}) or 'q' to quit: ")
            .strip()
            .lower()
        )
        if choice == "q":
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(subdirs):
            return subdirs[int(choice) - 1]
        print("Invalid choice, please enter a number from the list or 'q'.")


def list_subdirectories(directory: Path) -> list[Path]:
    """List the immediate subdirectories of a directory, sorted by name.

    Only direct children are returned. Nested subdirectories and regular
    files are excluded. If the directory cannot be read because of a
    permission error, a message is printed and an empty list is returned.

    Args:
        directory: Path of the directory to scan.

    Returns:
        A list of ``Path`` objects for each immediate subdirectory, sorted
        by name. The list is empty if ``directory`` contains no
        subdirectories or cannot be read.

    Raises:
        FileNotFoundError: If ``directory`` does not exist.
        NotADirectoryError: If ``directory`` exists but is not a directory.

    Note:
        Entries are sorted by full path, which for direct children of the
        same directory is the same as sorting by name.
    """

    try:
        return sorted(p for p in directory.iterdir() if p.is_dir())
    except PermissionError:
        print(f"Permission denied: cannot read '{directory}'.")
        return []
