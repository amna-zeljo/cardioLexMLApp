"use client"

import { AlgorithmCard } from "./algorithm-card"
import { TreeDeciduous, Zap, Brain, CircleDot, TrendingUp } from "lucide-react"

const algorithms = [
  {
    name: "Random Forest",
    description: "Ensemble of decision trees with bagging for robust predictions",
    accuracy: 0.945,
    precision: 0.932,
    recall: 0.951,
    f1Score: 0.941,
    status: "ready" as const,
    icon: <TreeDeciduous className="h-5 w-5" />,
  },
  {
    name: "XGBoost",
    description: "Gradient boosting with regularization for high performance",
    accuracy: 0.958,
    precision: 0.947,
    recall: 0.962,
    f1Score: 0.954,
    status: "ready" as const,
    icon: <Zap className="h-5 w-5" />,
  },
  {
    name: "Neural Network",
    description: "Deep learning model with concept embedding layers",
    accuracy: 0.932,
    precision: 0.921,
    recall: 0.945,
    f1Score: 0.933,
    status: "training" as const,
    icon: <Brain className="h-5 w-5" />,
  },
  {
    name: "Support Vector Machine",
    description: "Kernel-based classifier with RBF kernel for non-linear boundaries",
    accuracy: 0.917,
    precision: 0.905,
    recall: 0.928,
    f1Score: 0.916,
    status: "ready" as const,
    icon: <CircleDot className="h-5 w-5" />,
  },
  {
    name: "Logistic Regression",
    description: "Interpretable baseline model with L2 regularization",
    accuracy: 0.894,
    precision: 0.882,
    recall: 0.901,
    f1Score: 0.891,
    status: "evaluating" as const,
    icon: <TrendingUp className="h-5 w-5" />,
  },
]

export function AlgorithmsSection() {
  return (
    <section className="space-y-4">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">ML Algorithms</h2>
        <p className="text-muted-foreground">
          Five trained models using concept embeddings for cardiovascular predictions
        </p>
      </div>
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {algorithms.map((algo) => (
          <AlgorithmCard key={algo.name} {...algo} />
        ))}
      </div>
    </section>
  )
}
