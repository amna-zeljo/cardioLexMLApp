"use client"

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts"

const data = [
  {
    algorithm: "Random Forest",
    accuracy: 94.5,
    precision: 93.2,
    recall: 95.1,
  },
  {
    algorithm: "XGBoost",
    accuracy: 95.8,
    precision: 94.7,
    recall: 96.2,
  },
  {
    algorithm: "Neural Net",
    accuracy: 93.2,
    precision: 92.1,
    recall: 94.5,
  },
  {
    algorithm: "SVM",
    accuracy: 91.7,
    precision: 90.5,
    recall: 92.8,
  },
  {
    algorithm: "Logistic Reg",
    accuracy: 89.4,
    precision: 88.2,
    recall: 90.1,
  },
]

export function PerformanceChart() {
  return (
    <Card className="col-span-full border-border/50">
      <CardHeader>
        <CardTitle>Algorithm Performance Comparison</CardTitle>
        <CardDescription>
          Accuracy, Precision, and Recall metrics across all trained models
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="h-[350px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
              <XAxis 
                dataKey="algorithm" 
                className="text-xs fill-muted-foreground"
                tick={{ fill: 'currentColor' }}
              />
              <YAxis 
                domain={[80, 100]} 
                className="text-xs fill-muted-foreground"
                tick={{ fill: 'currentColor' }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: 'hsl(var(--card))',
                  border: '1px solid hsl(var(--border))',
                  borderRadius: '8px',
                }}
                labelStyle={{ color: 'hsl(var(--foreground))' }}
              />
              <Legend />
              <Bar dataKey="accuracy" name="Accuracy" fill="hsl(0, 72%, 51%)" radius={[4, 4, 0, 0]} />
              <Bar dataKey="precision" name="Precision" fill="hsl(0, 40%, 35%)" radius={[4, 4, 0, 0]} />
              <Bar dataKey="recall" name="Recall" fill="hsl(0, 60%, 70%)" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </CardContent>
    </Card>
  )
}
