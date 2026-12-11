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
