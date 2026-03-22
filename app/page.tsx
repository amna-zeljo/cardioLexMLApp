import { Header } from "@/components/dashboard/header"
import { StatsCards } from "@/components/dashboard/stats-cards"
import { AlgorithmsSection } from "@/components/dashboard/algorithms-section"
import { PerformanceChart } from "@/components/dashboard/performance-chart"
import { EmbeddingVisualization } from "@/components/dashboard/embedding-visualization"
import { FeatureImportance } from "@/components/dashboard/feature-importance"

export default function DashboardPage() {
  return (
    <div className="min-h-screen bg-background">
      <Header />
      <main className="container py-8 space-y-8">
        <div className="space-y-2">
          <h1 className="text-3xl font-bold tracking-tight">
            Cardiovascular Prediction Dashboard
          </h1>
          <p className="text-muted-foreground max-w-3xl">
            AI-powered cardiovascular disease prediction using concept embeddings. 
            This platform leverages machine learning algorithms to analyze patient 
            data and provide risk assessments through learned semantic representations.
          </p>
        </div>

        <StatsCards />

        <AlgorithmsSection />

        <div className="grid gap-4 lg:grid-cols-2">
          <EmbeddingVisualization />
          <FeatureImportance />
        </div>

        <PerformanceChart />

        <footer className="border-t border-border pt-6 mt-8">
          <div className="flex flex-col md:flex-row justify-between items-center gap-4">
            <p className="text-sm text-muted-foreground">
              CardioLex - Machine Learning for Cardiovascular Predictions
            </p>
            <p className="text-sm text-muted-foreground">
              Built with concept embedding technology for AI-driven health insights
            </p>
          </div>
        </footer>
      </main>
    </div>
  )
}
