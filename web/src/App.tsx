import React, { useCallback, useEffect, useState } from 'react';
import {
  ArrowLeft,
  Cpu,
  Disc3,
  ExternalLink,
  FolderPlus,
  Import,
  Play,
  Sliders,
  Volume2,
} from 'lucide-react';
import {
  createProject,
  deleteProject,
  importProjectArchive,
  listProjects,
  listTracks,
} from './api/client';
import { AgentActivityIndicator } from './components/AgentActivityIndicator';
import { useProjectLiveSync } from './hooks/useProjectLiveSync';
import { useRoute } from './hooks/useRoute';
import { LanguageSwitcher, useI18n } from './i18n';
import type { TranslationKey } from './i18n/translations';
import { AiRunnerPage } from './pages/AiRunnerPage';
import { ImportAuditPage } from './pages/ImportAuditPage';
import { LiveDeckPage } from './pages/LiveDeckPage';
import { MasterExportPage } from './pages/MasterExportPage';
import { ProjectsPage } from './pages/ProjectsPage';
import { StageVisualizerPage } from './pages/StageVisualizerPage';
import { TransitionDeckPage } from './pages/TransitionDeckPage';
import type { ProjectSummary, TrackView } from './types/dijay';

type StudioTab = 'import' | 'ai' | 'deck' | 'export';

const TABS: Array<{ id: StudioTab; step: number; labelKey: TranslationKey; icon: React.ReactNode }> = [
  { id: 'import', step: 1, labelKey: 'app.tab.import', icon: <Import className="h-4 w-4" /> },
  { id: 'ai', step: 2, labelKey: 'app.tab.ai', icon: <Cpu className="h-4 w-4" /> },
  { id: 'deck', step: 3, labelKey: 'app.tab.deck', icon: <Sliders className="h-4 w-4" /> },
  { id: 'export', step: 4, labelKey: 'app.tab.export', icon: <Volume2 className="h-4 w-4" /> },
];

export default function App() {
  const { t } = useI18n();
  const { route, navigate } = useRoute();
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [loadingProjects, setLoadingProjects] = useState(true);
  const [tracks, setTracks] = useState<TrackView[]>([]);
  const [activeTab, setActiveTab] = useState<StudioTab>('import');
  const [newProjectName, setNewProjectName] = useState('');
  const [showNewInput, setShowNewInput] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [importProgress, setImportProgress] = useState<{
    fileName: string;
    phase: 'uploading' | 'extracting';
    loaded: number;
    total: number;
    pct: number;
  } | null>(null);

  const selectedProject =
    route.page === 'projects'
      ? ''
      : route.page === 'stage'
      ? route.slug ?? ''
      : route.slug;
  const liveSync = useProjectLiveSync(
    selectedProject,
    route.page === 'studio' && Boolean(selectedProject),
  );

  const refreshProjects = useCallback(async () => {
    setLoadingProjects(true);
    try {
      const res = await listProjects();
      setProjects(res.projects);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingProjects(false);
    }
  }, []);

  const refreshTracks = useCallback(async () => {
    if (route.page !== 'studio' || !route.slug) {
      setTracks([]);
      return;
    }
    try {
      const res = await listTracks(route.slug);
      setTracks(res.tracks);
    } catch {
      setTracks([]);
    }
  }, [route]);

  useEffect(() => {
    void refreshProjects();
  }, [refreshProjects]);

  useEffect(() => {
    void refreshTracks();
  }, [refreshTracks]);

  useEffect(() => {
    if (liveSync.scopeRevisions.project > 0) {
      void refreshTracks();
      void refreshProjects();
    }
  }, [liveSync.scopeRevisions.project, refreshTracks, refreshProjects]);

  const handleCreateProjectByName = useCallback(
    async (rawName: string) => {
      const trimmed = rawName.trim();
      if (!trimmed) return;
      setErrorMsg(null);
      try {
        await createProject(trimmed);
        await refreshProjects();
        setActiveTab('import');
        navigate({ page: 'studio', slug: trimmed });
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    },
    [navigate, refreshProjects],
  );

  const handleCreateProjectForm = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newProjectName.trim();
    if (!trimmed) return;
    await handleCreateProjectByName(trimmed);
    setNewProjectName('');
    setShowNewInput(false);
  };

  const handleImportArchive = useCallback(
    async (file: File) => {
      setErrorMsg(null);
      setImportProgress({
        fileName: file.name,
        phase: 'uploading',
        loaded: 0,
        total: file.size,
        pct: 0,
      });
      try {
        const res = await importProjectArchive(file, {
          autoRename: true,
          onProgress: (info) => {
            setImportProgress({
              fileName: file.name,
              phase: info.phase,
              loaded: info.loaded,
              total: info.total,
              pct: info.pct,
            });
          },
        });
        await refreshProjects();
        setActiveTab('import');
        navigate({ page: 'studio', slug: res.import.project_name });
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setImportProgress(null);
      }
    },
    [navigate, refreshProjects],
  );

  const handleDeleteProject = useCallback(
    async (slug: string) => {
      setErrorMsg(null);
      try {
        await deleteProject(slug);
        await refreshProjects();
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
        throw err;
      }
    },
    [refreshProjects],
  );

  // Route 1: Project Directory Landing Page (`/`)
  if (route.page === 'projects') {
    return (
      <ProjectsPage
        projects={projects}
        loading={loadingProjects}
        errorMsg={errorMsg}
        importProgress={importProgress}
        onCreateProject={handleCreateProjectByName}
        onImportArchive={handleImportArchive}
        onProjectImported={async (projectName) => {
          await refreshProjects();
          setActiveTab('import');
          navigate({ page: 'studio', slug: projectName });
        }}
        onDeleteProject={handleDeleteProject}
        onSelectStudio={(slug) => {
          setActiveTab('import');
          navigate({ page: 'studio', slug });
        }}
        onSelectLive={(slug) => navigate({ page: 'live', slug })}
      />
    );
  }

  // Route 3: Full-Screen Live DJ Performance Deck (`/:slug/play`)
  if (route.page === 'live') {
    return (
      <LiveDeckPage
        projectName={route.slug}
        onBackToStudio={() => navigate({ page: 'studio', slug: route.slug })}
        onBackToProjects={() => navigate({ page: 'projects' })}
      />
    );
  }

  // Route 4: 3-Screen Auditorium Stage LED Visualizer (`/stage` or `/:slug/stage`)
  if (route.page === 'stage') {
    return <StageVisualizerPage projectName={route.slug} />;
  }

  // Route 2: Existing 4-Step Studio Workspace (`/:slug`)
  const projectExists =
    loadingProjects || projects.some((p) => p.project_name === selectedProject);
  const liveUrl = `/${encodeURIComponent(selectedProject)}/play`;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => navigate({ page: 'projects' })}
              title={t('app.backToProjectsTooltip')}
              className="flex items-center gap-3 text-left transition hover:opacity-90"
            >
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-emerald-500 text-zinc-950 shadow-lg shadow-cyan-500/20">
                <Disc3 className="h-5 w-5" />
              </div>
              <div>
                <div className="text-base font-bold tracking-tight text-zinc-100">
                  dijay <span className="text-cyan-400">Studio</span>
                </div>
                <div className="text-[11px] text-zinc-400">
                  {t('app.tagline')}
                </div>
              </div>
            </button>

            <button
              type="button"
              onClick={() => navigate({ page: 'projects' })}
              className="hidden sm:inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/80 px-2.5 py-1 text-xs font-medium text-zinc-400 hover:border-cyan-500/50 hover:text-cyan-300"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              {t('app.allProjects')}
            </button>
          </div>

          {/* Project Selector, Live DJ Deck Launch, New Project & Language */}
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedProject}
              onChange={(e) => {
                if (e.target.value) {
                  navigate({ page: 'studio', slug: e.target.value });
                }
              }}
              className="rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-sm font-medium text-zinc-100 focus:border-cyan-500 focus:outline-none"
            >
              {!projectExists && <option value={selectedProject}>{selectedProject}</option>}
              {projects.map((p) => (
                <option key={p.project_name} value={p.project_name}>
                  {p.project_name} ({t('app.tracksCount', { count: p.track_count })})
                </option>
              ))}
            </select>

            {/* Launch Live DJ Deck */}
            <div className="inline-flex items-center overflow-hidden rounded-xl bg-gradient-to-r from-fuchsia-500 via-purple-500 to-cyan-500 shadow-lg shadow-fuchsia-500/20">
              <button
                type="button"
                onClick={() => navigate({ page: 'live', slug: selectedProject })}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-bold text-white transition hover:bg-black/15"
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                {t('app.liveDeck')}
              </button>
              <a
                href={liveUrl}
                target="_blank"
                rel="noreferrer"
                title={t('app.liveDeckNewTabTitle')}
                className="inline-flex items-center justify-center border-l border-white/20 px-2 py-1.5 text-white transition hover:bg-black/15"
              >
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>

            <button
              type="button"
              onClick={() => setShowNewInput((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-semibold text-zinc-200 hover:border-cyan-500/60"
            >
              <FolderPlus className="h-3.5 w-3.5 text-cyan-400" />
              {t('app.newSet')}
            </button>

            {showNewInput && (
              <form onSubmit={handleCreateProjectForm} className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={newProjectName}
                  onChange={(e) => setNewProjectName(e.target.value)}
                  placeholder={t('app.newSetPlaceholder')}
                  className="w-36 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-100 focus:border-cyan-500 focus:outline-none"
                />
                <button
                  type="submit"
                  className="rounded-lg bg-cyan-500 px-3 py-1 text-xs font-bold text-zinc-950 hover:bg-cyan-400"
                >
                  {t('app.create')}
                </button>
              </form>
            )}

            <AgentActivityIndicator
              connected={liveSync.connected}
              activity={liveSync.activity}
            />

            <LanguageSwitcher />
          </div>
        </div>

        {/* 4-Stage Stepper Navigation */}
        <div className="mx-auto max-w-7xl px-4 pb-3 sm:px-6">
          <nav className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-2 rounded-xl border px-3.5 py-2.5 text-left text-xs font-semibold transition ${
                    active
                      ? 'border-cyan-500 bg-cyan-500/15 text-cyan-200'
                      : 'border-zinc-800/80 bg-zinc-900/50 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                  }`}
                >
                  <span
                    className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-bold ${
                      active ? 'bg-cyan-500 text-zinc-950' : 'bg-zinc-800 text-zinc-300'
                    }`}
                  >
                    {tab.step}
                  </span>
                  {tab.icon}
                  <span className="truncate">{t(tab.labelKey)}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {errorMsg && (
          <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
            {errorMsg}
          </div>
        )}

        {!projectExists ? (
          <div className="rounded-2xl border border-dashed border-zinc-800 bg-zinc-900/40 p-12 text-center">
            <h2 className="text-lg font-semibold text-zinc-100">
              {t('app.projectNotFoundTitle', { slug: selectedProject })}
            </h2>
            <p className="mt-2 text-sm text-zinc-400">
              {t('app.projectNotFoundDesc')}
            </p>
            <button
              type="button"
              onClick={() => navigate({ page: 'projects' })}
              className="mt-5 inline-flex items-center gap-1.5 rounded-xl bg-cyan-500 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-cyan-400"
            >
              <ArrowLeft className="h-4 w-4" />
              {t('app.backToProjectsTooltip')}
            </button>
          </div>
        ) : (
          <>
            {activeTab === 'import' && (
              <ImportAuditPage
                projectName={selectedProject}
                tracks={tracks}
                onRefresh={async () => {
                  await refreshTracks();
                  await refreshProjects();
                }}
                onNextStep={() => setActiveTab('ai')}
              />
            )}
            {activeTab === 'ai' && (
              <AiRunnerPage
                projectName={selectedProject}
                tracks={tracks}
                onRefresh={async () => {
                  await refreshTracks();
                  await refreshProjects();
                }}
                onNextStep={() => setActiveTab('deck')}
              />
            )}
            {activeTab === 'deck' && (
              <TransitionDeckPage
                projectName={selectedProject}
                tracks={tracks}
                onNextStep={() => setActiveTab('export')}
                syncRevision={
                  liveSync.scopeRevisions.plan +
                  liveSync.scopeRevisions.previews +
                  liveSync.scopeRevisions.samples
                }
                previewsSyncRevision={liveSync.scopeRevisions.previews}
                agentActivity={liveSync.activity}
                recentlyUpdatedTransition={liveSync.recentlyUpdatedTransition}
              />
            )}
            {activeTab === 'export' && (
              <MasterExportPage
                projectName={selectedProject}
                syncRevision={liveSync.scopeRevisions.export}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}
