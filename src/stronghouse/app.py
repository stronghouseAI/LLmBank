"""Wire settings, storage and services together into the FastAPI app.

This is the only place that constructs concrete services, so tests can build an
app with fakes by passing their own Services object.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from stronghouse import __version__
from stronghouse.api.agent_routes import router as agent_router
from stronghouse.api.bookcheck_routes import router as bookcheck_router
from stronghouse.api.errors import install_error_handlers
from stronghouse.api.job_routes import router as job_router
from stronghouse.api.log_routes import router as log_router
from stronghouse.api.private_routes import router as private_router
from stronghouse.api.routes import router
from stronghouse.config import Settings
from stronghouse.core.freshness_sources import APPROVED_ADDRESSES
from stronghouse.core.jobs import Job
from stronghouse.core.launch_args import ExtraArgsError, build_server_args
from stronghouse.core.machine_profile import machine_profile
from stronghouse.core.models import HardwareProfile, LaunchPlan, MachineProfile, MemorySpeeds
from stronghouse.core.run_setup import plan_with_settings
from stronghouse.services.approved_web import ApprovedWeb
from stronghouse.services.book_checker import BookChecker
from stronghouse.services.converted_books import ConvertedBooks
from stronghouse.services.download_manager import DownloadManager
from stronghouse.services.engine import EngineController
from stronghouse.services.hardware_probe import probe_hardware
from stronghouse.services.huggingface import HuggingFaceClient
from stronghouse.services.job_runner import JobError, JobRunner
from stronghouse.services.library_indexer import LibraryIndexer
from stronghouse.services.notes_folder import NotesFolder
from stronghouse.services.notifier import DesktopNotifier
from stronghouse.services.private_mode import PrivateMode
from stronghouse.services.quest_runner import QuestRunner
from stronghouse.services.skills import APP_HEADERS, WEB_TIMEOUT, SkillExecutor
from stronghouse.storage.agent_store import AgentStore
from stronghouse.storage.job_store import JobStore
from stronghouse.storage.library_db import LibraryStore


@dataclass
class Services:
    store: LibraryStore
    indexer: LibraryIndexer
    hub: HuggingFaceClient
    downloads: DownloadManager
    engine: EngineController
    probe_hardware: Callable[[], HardwareProfile]
    settings: Settings
    agents: AgentStore
    quests: QuestRunner
    # Runs skills for agents and the Chat page's internet access; each use is approved first.
    skills: SkillExecutor
    private: PrivateMode
    jobs: JobRunner | None = None
    book_checks: BookChecker | None = None

    def machine(self, hardware: HardwareProfile) -> MachineProfile:
        """Backend, model size limits and memory speeds for this machine."""
        return machine_profile(hardware, self.settings.speed_overrides)

    def memory_speeds(self, hardware: HardwareProfile) -> MemorySpeeds:
        """Speeds for the forecast: the person's settings, else a guess for this hardware."""
        return self.machine(hardware).memory_speeds

    def engine_command_preview(self, model_path: Path, plan: LaunchPlan) -> list[str]:
        """The exact llama-server command a plan would run, for display and copy-paste."""
        settings = self.settings
        return build_server_args(
            settings.llama_server_path, model_path, plan, settings.host, settings.engine_port
        )

    def load_model_for_job(self, job: Job) -> str:
        """Make sure the job's model is loaded or loading; return its file name.

        A job with no model uses whatever is loaded. A job for another model replaces
        the loaded one, planned with Auto-fit and the job's saved settings.

        Raises:
            JobError: if no model is loaded, or the job's model is gone or unplannable.
        """
        status = self.engine.status()
        if job.model_id is None:
            if status.model_path is None:
                raise JobError("No model is loaded. Load one on the Run page or pick one.")
            return Path(status.model_path).name
        entry = self.store.get(job.model_id)
        if entry is None:
            raise JobError(f"Model {job.model_id} is no longer in the vault.")
        if status.model_path == entry.path:
            return entry.filename
        try:
            profile = self.indexer.profile(Path(entry.path))
            self.engine.stop()  # free its GPU memory first, or the plan sees a full GPU
            plan = plan_with_settings(
                profile, self.probe_hardware(), job.plan_settings, self.settings.extra_args
            )
        except (ValueError, OSError, ExtraArgsError) as error:
            raise JobError(f"Could not plan {entry.filename}: {error}") from error
        if plan.blocked:
            raise JobError(plan.blocked)
        self.engine.start(Path(entry.path), plan)
        return entry.filename


def build_services(settings: Settings) -> Services:
    store = LibraryStore(settings.database_path)
    indexer = LibraryIndexer(store, settings.archive_dir)
    hub = HuggingFaceClient(settings.huggingface_url, settings.huggingface_token)
    engine = EngineController(
        settings.llama_server_path,
        settings.host,
        settings.engine_port,
        log_path=settings.engine_log_path,
        pid_path=settings.engine_pid_path,
    )
    downloads = DownloadManager(hub, indexer, settings.archive_dir, engine.version)
    agents = AgentStore(settings.agents_database_path)
    private = PrivateMode(settings.private_marker_path, start_on=settings.private)
    notes = NotesFolder(settings.book_notes_dir)
    converted = ConvertedBooks(settings.converted_books_dir)
    skills = SkillExecutor(
        agents.add_note,
        is_offline=lambda: private.on,
        write_text=engine.write_text,
        book_points=notes.points,
        converted=converted,
    )
    quests = QuestRunner(agents, engine, skills)
    services = Services(
        store=store,
        indexer=indexer,
        hub=hub,
        downloads=downloads,
        engine=engine,
        probe_hardware=lambda: probe_hardware(
            list_engine_devices=engine.list_devices,
            forced_backend=settings.gpu_backend,
            archive_dir=settings.archive_dir,
        ),
        settings=settings,
        agents=agents,
        quests=quests,
        skills=skills,
        private=private,
    )
    services.jobs = JobRunner(
        JobStore(settings.jobs_database_path),
        engine,
        load_model=services.load_model_for_job,
        notify=DesktopNotifier(settings.notify).notify,
        output_dir=settings.jobs_output_dir,
    )
    services.book_checks = BookChecker(
        settings.books_dir,
        notes,
        engine,
        open_web=lambda: ApprovedWeb(
            APPROVED_ADDRESSES,
            httpx.Client(timeout=WEB_TIMEOUT, headers=APP_HEADERS),
            is_offline=lambda: private.on,
        ),
        is_private=lambda: private.on,
        notify=DesktopNotifier(settings.notify).notify,
        books_per_run=settings.books_per_check,
        converted=converted,
    )
    return services


class UiFiles(StaticFiles):
    """The web UI, always revalidated so a `git pull` shows up on the next page load.

    Without this, browsers may keep using an old app.js for a while after an update.
    """

    async def get_response(self, path: str, scope):  # type: ignore[no-untyped-def]
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(services: Services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # A llama-server from a run that crashed or was killed still holds GPU memory
        # and the engine port; nothing else would ever stop it.
        services.engine.stop_leftovers()
        if services.jobs is not None:
            services.jobs.start()
        if services.book_checks is not None:
            services.book_checks.start()
        yield
        if services.book_checks is not None:
            services.book_checks.stop()
        if services.jobs is not None:
            services.jobs.stop()
        # Never leave a llama-server holding GPU memory after the app quits.
        services.engine.stop()

    app = FastAPI(title="StronghouseAI", version=__version__, lifespan=lifespan)
    app.state.services = services
    install_error_handlers(app)
    app.include_router(router)
    app.include_router(agent_router)
    app.include_router(job_router)
    app.include_router(bookcheck_router)
    app.include_router(log_router)
    app.include_router(private_router)
    static_dir = resources.files("stronghouse.ui") / "static"
    app.mount("/", UiFiles(directory=str(static_dir), html=True), name="ui")
    return app
