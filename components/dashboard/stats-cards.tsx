"use client"

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Brain, Database, TrendingUp, Layers } from "lucide-react"

const stats = [
  {
    title: "Models Trained",
    value: "5",
    description: "Active ML algorithms",
    icon: Brain,
    trend: "+2 this week",
  },
  {
    title: "Embedding Dimensions",
    value: "128",
    description: "Concept vector size",
    icon: Layers,
    trend: "Optimized",
  },
  {
    title: "Training Samples",
    value: "45,892",
    description: "Processed records",
    icon: Database,
    trend: "+12.5%",
  },
  {
    title: "Avg. Accuracy",
    value: "94.2%",
    description: "Across all models",
    icon: TrendingUp,
    trend: "+3.1%",
  },
]

export function StatsCards() {
  return (
    <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
      {stats.map((stat) => (
        <Card key={stat.title} className="border-border/50">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              {stat.title}
            </CardTitle>
            <stat.icon className="h-4 w-4 text-primary" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{stat.value}</div>
            <p className="text-xs text-muted-foreground mt-1">
              {stat.description}
            </p>
            <p className="text-xs text-primary mt-2 font-medium">{stat.trend}</p>
          </CardContent>
        </Card>
      ))}
    </div>
  )
}
