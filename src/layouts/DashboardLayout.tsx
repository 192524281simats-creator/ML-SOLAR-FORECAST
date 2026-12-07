import { useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Clock,
  Cpu,
  Database,
  FileSpreadsheet,
  HeartPulse,
  Info,
  LayoutDashboard,
  LineChart,
  Menu,
  Radio,
  Settings,
  SlidersHorizontal,
  Sun,
  Trophy,
  X,
} from 'lucide-react';

const NAV_GROUPS = [
  {
    label: 'Overview',
    items: [{ to: '/', label: 'Dashboard', icon: LayoutDashboard }],
  },
  {
    label: 'Historical Pipeline',
    items: [
      { to: '/datasets', label: 'Dataset Management', icon: Database },
      { to: '/health-check', label: 'Dataset Health Check', icon: HeartPulse },
      { to: '/preprocessing', label: 'Data Preprocessing', icon: SlidersHorizontal },
      { to: '/analytics', label: 'Historical Analytics', icon: LineChart },
    ],
  },
  {
    label: 'Multi-Algorithm ML',
    items: [
      { to: '/architecture', label: 'Model Architecture', icon: Cpu },
      { to: '/training', label: 'Model Training', icon: BrainCircuit },
      { to: '/comparison', label: 'Algorithm Comparison', icon: Trophy },
      { to: '/evaluation', label: 'Model Evaluation', icon: BarChart3 },
    ],
  },
  {
    label: 'Forecasting & Live Stream',
    items: [
      { to: '/forecast-historical', label: 'Historical Forecasting', icon: Clock },
      { to: '/realtime', label: 'Real-Time Monitoring', icon: Radio },
      { to: '/forecast-live', label: 'Live Forecasting', icon: Activity },
      { to: '/predictions', label: 'Prediction History', icon: Sun },
    ],
  },
  {
    label: 'System',
    items: [
      { to: '/reports', label: 'Reports & Exports', icon: FileSpreadsheet },
      { to: '/settings', label: 'Settings', icon: Settings },
      { to: '/about', label: 'About Project', icon: Info },
    ],
  },
];

export function DashboardLayout() {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Mobile Backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/60 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Deep Navy Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-68 flex-col bg-[#0B1528] text-slate-100 transition-transform duration-200 lg:static lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-amber-500 text-slate-950 shadow-sm">
              <Sun className="h-5 w-5" />
            </div>
            <div>
              <div className="font-display text-sm font-bold tracking-wider text-white">
                SOLAR FORECAST AI
              </div>
              <div className="text-[11px] font-medium text-sky-300">
                Hybrid ANN-GRU &amp; Multi-Model
              </div>
            </div>
          </div>
          <button
            type="button"
            className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-white lg:hidden"
            onClick={() => setSidebarOpen(false)}
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
          {NAV_GROUPS.map((group) => (
            <div key={group.label}>
              <div className="px-3 pb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                {group.label}
              </div>
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.to === '/'}
                      onClick={() => setSidebarOpen(false)}
                      className={({ isActive }) =>
                        `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                          isActive
                            ? 'bg-sky-500/20 text-sky-300 ring-1 ring-sky-400/30'
                            : 'text-slate-300 hover:bg-slate-800/70 hover:text-white'
                        }`
                      }
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      <span className="truncate">{item.label}</span>
                    </NavLink>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className="border-t border-slate-800 px-5 py-3 text-xs text-slate-400">
          Academic Project &bull; Deep Learning Time-Series Forecasting
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex items-center justify-between border-b border-slate-200 bg-white/95 px-4 py-3 backdrop-blur lg:hidden">
          <button
            type="button"
            onClick={() => setSidebarOpen(true)}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-sm font-medium text-slate-700"
          >
            <Menu className="h-4 w-4" />
            <span>Menu</span>
          </button>
          <span className="font-display text-sm font-bold text-slate-900">SOLAR FORECAST AI</span>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-5 sm:p-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
