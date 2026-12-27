
"""
Persistent storage for user-developed strategies.
"""

import json
import os
import re

from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

from strategy_builder.composer import StrategyComposer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

STORAGE_DIR = (
    PROJECT_ROOT / "data" / "custom_strategies"
)


class StrategyStorage:

    @staticmethod
    def initialize():

        STORAGE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

    @staticmethod
    def timestamp():

        return datetime.now(
            timezone.utc
        ).isoformat()

    @classmethod
    def get_path(cls, strategy_id):

        if not isinstance(strategy_id, str):
            raise ValueError("Invalid strategy ID")

        if not re.fullmatch(
            r"[a-f0-9]{32}",
            strategy_id
        ):
            raise ValueError("Invalid strategy ID")

        return STORAGE_DIR / f"{strategy_id}.json"

    @staticmethod
    def write_file(path, record):

        temp_path = path.with_name(
            f"{path.stem}.{uuid4().hex}.tmp"
        )

        try:

            with open(
                temp_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    record,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False
                )

            os.replace(temp_path, path)

        finally:

            if temp_path.exists():
                temp_path.unlink()

    @classmethod
    def save(cls, config):

        cls.initialize()

        config = StrategyComposer.create(
            config.to_dict()
        )

        strategy_id = uuid4().hex

        timestamp = cls.timestamp()

        record = {
            "id": strategy_id,

            "name": config.name,

            "created_at": timestamp,

            "updated_at": timestamp,

            "config": config.to_dict()
        }

        path = cls.get_path(strategy_id)

        cls.write_file(path, record)

        return record

    @classmethod
    def get(cls, strategy_id):

        cls.initialize()

        path = cls.get_path(strategy_id)

        if not path.exists():
            raise FileNotFoundError(
                "Strategy not found"
            )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            record = json.load(file)

        StrategyComposer.create(
            record["config"]
        )

        return record

    @classmethod
    def list_strategies(cls):

        cls.initialize()

        strategies = []

        for path in STORAGE_DIR.glob("*.json"):

            record = cls.get(path.stem)

            strategies.append(record)

        return sorted(
            strategies,
            key=lambda item: item["updated_at"],
            reverse=True
        )

    @classmethod
    def load_config(cls, strategy_id):

        record = cls.get(strategy_id)

        return StrategyComposer.create(
            record["config"]
        )

    @classmethod
    def update(cls, strategy_id, updates):

        if not isinstance(updates, dict):
            raise ValueError(
                "Updates must be a dictionary"
            )

        record = cls.get(strategy_id)

        updated_config = (
            StrategyComposer.merge_config(
                record["config"],
                updates
            )
        )

        config = StrategyComposer.create(
            updated_config
        )

        record["name"] = config.name

        record["config"] = config.to_dict()

        record["updated_at"] = cls.timestamp()

        cls.write_file(
            cls.get_path(strategy_id),
            record
        )

        return record

    @classmethod
    def delete(cls, strategy_id):

        path = cls.get_path(strategy_id)

        if not path.exists():
            raise FileNotFoundError(
                "Strategy not found"
            )

        path.unlink()

        return {
            "status": "SUCCESS",
            "id": strategy_id,
            "message": "Strategy deleted"
        }
