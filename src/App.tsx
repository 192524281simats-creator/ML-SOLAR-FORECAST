import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { DashboardLayout } from './layouts/DashboardLayout';
import { AboutProjectPage } from './pages/AboutProjectPage';
import { AlgorithmComparisonPage } from './pages/AlgorithmComparisonPage';
import { DashboardPage } from './pages/DashboardPage';
import { DataPreprocessingPage } from './pages/DataPreprocessingPage';
import { DatasetHealthCheckPage } from './pages/DatasetHealthCheckPage';
import { DatasetManagementPage } from './pages/DatasetManagementPage';
import { HistoricalAnalyticsPage } from './pages/HistoricalAnalyticsPage';
import { HistoricalForecastingPage } from './pages/HistoricalForecastingPage';
import { LiveForecastingPage } from './pages/LiveForecastingPage';
import { ModelArchitecturePage } from './pages/ModelArchitecturePage';
import { ModelEvaluationPage } from './pages/ModelEvaluationPage';
import { ModelTrainingPage } from './pages/ModelTrainingPage';
import { PredictionHistoryPage } from './pages/PredictionHistoryPage';
import { RealTimeMonitoringPage } from './pages/RealTimeMonitoringPage';
import { ReportsPage } from './pages/ReportsPage';
import { SettingsPage } from './pages/SettingsPage';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<DashboardLayout />}>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/datasets" element={<DatasetManagementPage />} />
          <Route path="/health-check" element={<DatasetHealthCheckPage />} />
          <Route path="/preprocessing" element={<DataPreprocessingPage />} />
          <Route path="/analytics" element={<HistoricalAnalyticsPage />} />
          <Route path="/architecture" element={<ModelArchitecturePage />} />
          <Route path="/training" element={<ModelTrainingPage />} />
          <Route path="/comparison" element={<AlgorithmComparisonPage />} />
          <Route path="/evaluation" element={<ModelEvaluationPage />} />
          <Route path="/forecast-historical" element={<HistoricalForecastingPage />} />
          <Route path="/realtime" element={<RealTimeMonitoringPage />} />
          <Route path="/forecast-live" element={<LiveForecastingPage />} />
          <Route path="/predictions" element={<PredictionHistoryPage />} />
          <Route path="/reports" element={<ReportsPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/about" element={<AboutProjectPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
