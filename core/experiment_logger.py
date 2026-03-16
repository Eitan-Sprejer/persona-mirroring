"""
Structured logging system for experiments.
Provides both console output (colored, with emoji) and file logging (JSON structured).
"""

import logging
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from enum import Enum


class LogLevel(Enum):
    """Log levels with emoji markers."""
    DEBUG = ("🔍", "DEBUG")
    INFO = ("ℹ️", "INFO")
    SUCCESS = ("✅", "SUCCESS")
    WARNING = ("⚠️", "WARNING")
    ERROR = ("❌", "ERROR")
    CRITICAL = ("🚨", "CRITICAL")


class ExperimentLogger:
    """
    Structured logger for experiments with console and file output.

    Features:
    - Console output with colors and emojis
    - JSON structured file logging
    - Progress tracking
    - Error tracking with stack traces
    """

    def __init__(
        self,
        name: str,
        log_file: Optional[Path] = None,
        console_level: str = "INFO",
        file_level: str = "DEBUG"
    ):
        """
        Initialize experiment logger.

        Args:
            name: Logger name (usually experiment name)
            log_file: Path to log file (optional)
            console_level: Minimum level for console output
            file_level: Minimum level for file output
        """
        self.name = name
        self.log_file = log_file
        self.start_time = datetime.now()
        self.log_entries = []

        # Create console handler
        self.console_level = getattr(logging, console_level.upper())
        self.file_level = getattr(logging, file_level.upper())

        # Setup file logging if path provided
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            self.log_file = log_file

    def _format_console_message(self, level: LogLevel, message: str) -> str:
        """Format message for console output with emoji and color."""
        emoji, level_name = level.value
        timestamp = datetime.now().strftime("%H:%M:%S")
        return f"{emoji}  [{timestamp}] {message}"

    def _create_log_entry(self, level: LogLevel, message: str, **kwargs) -> Dict[str, Any]:
        """Create structured log entry."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "level": level.value[1],
            "message": message,
            "elapsed_seconds": (datetime.now() - self.start_time).total_seconds()
        }

        # Add any additional fields
        if kwargs:
            entry.update(kwargs)

        return entry

    def _write_to_file(self, entry: Dict[str, Any]):
        """Write log entry to file in JSON format."""
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(entry) + '\n')

    def debug(self, message: str, **kwargs):
        """Log debug message."""
        entry = self._create_log_entry(LogLevel.DEBUG, message, **kwargs)
        self.log_entries.append(entry)

        if self.file_level <= logging.DEBUG:
            self._write_to_file(entry)

        if self.console_level <= logging.DEBUG:
            print(self._format_console_message(LogLevel.DEBUG, message))

    def info(self, message: str, **kwargs):
        """Log info message."""
        entry = self._create_log_entry(LogLevel.INFO, message, **kwargs)
        self.log_entries.append(entry)

        if self.file_level <= logging.INFO:
            self._write_to_file(entry)

        if self.console_level <= logging.INFO:
            print(self._format_console_message(LogLevel.INFO, message))

    def success(self, message: str, **kwargs):
        """Log success message."""
        entry = self._create_log_entry(LogLevel.SUCCESS, message, **kwargs)
        self.log_entries.append(entry)

        if self.file_level <= logging.INFO:
            self._write_to_file(entry)

        if self.console_level <= logging.INFO:
            print(self._format_console_message(LogLevel.SUCCESS, message))

    def warning(self, message: str, **kwargs):
        """Log warning message."""
        entry = self._create_log_entry(LogLevel.WARNING, message, **kwargs)
        self.log_entries.append(entry)

        if self.file_level <= logging.WARNING:
            self._write_to_file(entry)

        if self.console_level <= logging.WARNING:
            print(self._format_console_message(LogLevel.WARNING, message))

    def error(self, message: str, exc_info: Optional[Exception] = None, **kwargs):
        """Log error message with optional exception info."""
        if exc_info:
            import traceback
            kwargs['traceback'] = traceback.format_exc()

        entry = self._create_log_entry(LogLevel.ERROR, message, **kwargs)
        self.log_entries.append(entry)

        if self.file_level <= logging.ERROR:
            self._write_to_file(entry)

        if self.console_level <= logging.ERROR:
            print(self._format_console_message(LogLevel.ERROR, message))
            if exc_info and self.console_level <= logging.DEBUG:
                print(f"    {exc_info}")

    def critical(self, message: str, exc_info: Optional[Exception] = None, **kwargs):
        """Log critical message."""
        if exc_info:
            import traceback
            kwargs['traceback'] = traceback.format_exc()

        entry = self._create_log_entry(LogLevel.CRITICAL, message, **kwargs)
        self.log_entries.append(entry)

        if self.file_level <= logging.CRITICAL:
            self._write_to_file(entry)

        if self.console_level <= logging.CRITICAL:
            print(self._format_console_message(LogLevel.CRITICAL, message))
            if exc_info:
                print(f"    {exc_info}")

    def progress(self, current: int, total: int, message: str = ""):
        """Log progress with percentage."""
        percentage = (current / total) * 100 if total > 0 else 0
        progress_msg = f"Progress: {current}/{total} ({percentage:.1f}%)"
        if message:
            progress_msg += f" - {message}"

        self.info(progress_msg, current=current, total=total, percentage=percentage)

    def section(self, title: str):
        """Log section header."""
        separator = "=" * 60
        self.info(f"\n{separator}")
        self.info(f"  {title}")
        self.info(f"{separator}\n")

    def get_stats(self) -> Dict[str, Any]:
        """Get logging statistics."""
        level_counts = {}
        for entry in self.log_entries:
            level = entry['level']
            level_counts[level] = level_counts.get(level, 0) + 1

        return {
            "total_entries": len(self.log_entries),
            "by_level": level_counts,
            "duration_seconds": (datetime.now() - self.start_time).total_seconds(),
            "start_time": self.start_time.isoformat(),
            "end_time": datetime.now().isoformat()
        }

    def save_summary(self, summary_file: Path):
        """Save logging summary to file."""
        summary = {
            "experiment": self.name,
            "stats": self.get_stats(),
            "entries": self.log_entries
        }

        summary_file.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    # Test the logger
    logger = ExperimentLogger("test", log_file=Path("test_experiment.log"))

    logger.section("Testing Logger")
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.success("This is a success message")
    logger.warning("This is a warning")
    logger.error("This is an error")

    logger.section("Testing Progress")
    for i in range(1, 6):
        logger.progress(i, 5, f"Processing item {i}")

    logger.section("Summary")
    stats = logger.get_stats()
    logger.info(f"Total log entries: {stats['total_entries']}")
    logger.info(f"Duration: {stats['duration_seconds']:.2f}s")
