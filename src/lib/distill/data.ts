/*
 * Knowledge distillation measured on real models, exported offline by scripts/distill-export.ts: GPT-2 small (the
 * teacher) and distilgpt2 (the student, itself distilled from GPT-2 small) on the Training pages' sentence at three
 * temperatures, and both scored on a text neither saw (this site's glossary, as on the Scaling page).
 */
import raw from '../../data/distill.json'

export interface DistillModel { name: string; repo: string; layers: number; params: number }
export interface DistillTemp {
  T: number
  /** The teacher's top 10 tokens at this temperature, in GPT-2's spelling (Ġ for a leading space). */
  tokens: string[]
  teacher: number[]
  student: number[]
  /** Probability left for the other 50,247 tokens. */
  teacherRest: number
  studentRest: number
  /** The label's probability under each model. */
  label: number
  labelStudent: number
  /** The teacher's entropy in nats, KL(teacher ‖ student) in nats, and how many tokens the teacher gives over 1%. */
  entropy: number
  kl: number
  over1pct: number
}
export interface DistillTok {
  tok: string
  /** −log p of the actual next token under the teacher and the student. */
  t: number
  s: number
  /** KL(teacher ‖ student) at T = 1 for this position, and whether both put the same token first. */
  kl: number
  same: boolean
}
export const dist = raw as unknown as {
  teacher: DistillModel
  student: DistillModel
  one: { prompt: string[]; label: string; hardCE: number; temps: DistillTemp[] }
  text: { terms: string[]; first: string; tokens: number; scored: number; teacherLoss: number; studentLoss: number; kl: number; agree: number; per: DistillTok[] }
}
