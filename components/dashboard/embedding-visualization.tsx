"use client"

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ZAxis,
} from "recharts"

// Simulated t-SNE reduced embeddings
const healthyData = Array.from({ length: 50 }, (_, i) => ({
  x: Math.random() * 30 + 10,
  y: Math.random() * 30 + 50,
  z: Math.random() * 50 + 50,
  label: "Healthy",
}))

const atRiskData = Array.from({ length: 50 }, (_, i) => ({
  x: Math.random() * 30 + 55,
  y: Math.random() * 30 + 20,
  z: Math.random() * 50 + 50,
  label: "At Risk",
}))

export function EmbeddingVisualization() {
  return (
    <Card className="border-border/50">
      <CardHeader>
        <CardTitle>Concept Embedding Space</CardTitle>
        <CardDescription>
          2D t-SNE projection of 128-dimensional concept embeddings
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="h-[300px]">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
              <XAxis 
                type="number" 
                dataKey="x" 
                name="Dimension 1" 
                domain={[0, 100]}
                className="text-xs fill-muted-foreground"
                tick={{ fill: 'currentColor' }}
              />
              <YAxis 
                type="number" 
                dataKey="y" 
                name="Dimension 2" 
                domain={[0, 100]}
                className="text-xs fill-muted-foreground"
                tick={{ fill: 'currentColor' }}
              />
              <ZAxis type="number" dataKey="z" range={[20, 100]} />
              <Tooltip
                cursor={{ strokeDasharray: '3 3' }}
                contentStyle={{
                  backgroundColor: 'hsl(var(--card))',
                  border: '1px solid hsl(var(--border))',
                  borderRadius: '8px',
                }}
              />
              <Scatter name="Healthy" data={healthyData} fill="#22c55e" />
              <Scatter name="At Risk" data={atRiskData} fill="hsl(0, 72%, 51%)" />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
        <div className="flex justify-center gap-6 mt-4">
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 rounded-full bg-emerald-500" />
            <span className="text-sm text-muted-foreground">Healthy</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 rounded-full bg-[hsl(0,72%,51%)]" />
            <span className="text-sm text-muted-foreground">At Risk</span>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}
