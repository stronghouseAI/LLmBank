-- What a task really saved, checked on disk (ADR 0022).
-- NULL for tasks from before this was tracked, or that never finished.
ALTER TABLE quests ADD COLUMN files TEXT;  -- JSON {saved: [{path, size_bytes}], summary, warning}
