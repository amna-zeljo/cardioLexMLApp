"use client"

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Progress } from "@/components/ui/progress"

interface AlgorithmCardProps {
  name: string
  description: string
  accuracy: number
  precision: number
  recall: number
  f1Score: number
  status: "training" | "ready" | "evaluating"
  icon: React.ReactNode
}

export function AlgorithmCard({
  name,
  description,
  accuracy,
  precision,
  recall,
  f1Score,
  status,
  icon,
}: AlgorithmCardProps) {
  const statusColors = {
    training: "bg-amber-500/10 text-amber-600 border-amber-500/20",
    ready: "bg-emerald-500/10 text-emerald-600 border-emerald-500/20",
    evaluating: "bg-blue-500/10 text-blue-600 border-blue-500/20",
  }

  return (
    <Card className="border-border/50 hover:border-primary/30 transition-colors">
      <CardHeader className="pb-3">
        <div className="flex items-start justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-primary/10 text-primary">
              {icon}
            </div>
            <div>
              <CardTitle className="text-lg">{name}</CardTitle>
              <CardDescription className="text-sm mt-1">{description}</CardDescription>
            </div>
          </div>
          <Badge variant="outline" className={statusColors[status]}>
            {status.charAt(0).toUpperCase() + status.slice(1)}
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-2 gap-4">
          <MetricRow label="Accuracy" value={accuracy} />
          <MetricRow label="Precision" value={precision} />
          <MetricRow label="Recall" value={recall} />
          <MetricRow label="F1 Score" value={f1Score} />
        </div>
      </CardContent>
    </Card>
  )
}

function MetricRow({ label, value }: { label: string; value: number }) {
  return (
    <div className="space-y-1.5">
      <div className="flex justify-between text-sm">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-medium">{(value * 100).toFixed(1)}%</span>
      </div>
      <Progress value={value * 100} className="h-1.5" />
    </div>
  )
}
