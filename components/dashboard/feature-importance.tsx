"use client"

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Progress } from "@/components/ui/progress"

const features = [
  { name: "Blood Pressure (Systolic)", importance: 0.92 },
  { name: "Cholesterol Level", importance: 0.87 },
  { name: "Age Factor", importance: 0.84 },
  { name: "Heart Rate Variability", importance: 0.79 },
  { name: "BMI Index", importance: 0.73 },
  { name: "Glucose Level", importance: 0.68 },
  { name: "Physical Activity", importance: 0.62 },
  { name: "Smoking History", importance: 0.58 },
]

export function FeatureImportance() {
  return (
    <Card className="border-border/50">
      <CardHeader>
        <CardTitle>Feature Importance</CardTitle>
        <CardDescription>
          Most influential features in concept embeddings
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="space-y-4">
          {features.map((feature) => (
            <div key={feature.name} className="space-y-1.5">
              <div className="flex justify-between text-sm">
                <span className="text-muted-foreground">{feature.name}</span>
                <span className="font-medium">{(feature.importance * 100).toFixed(0)}%</span>
              </div>
              <Progress 
                value={feature.importance * 100} 
                className="h-2"
              />
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}
