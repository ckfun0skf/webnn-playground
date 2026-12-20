import { createRng } from "../../core/tensor";
import type { DataTable } from "../../data/table";

/**
 * Small example problems for people who have no data yet. They are generated (with a fixed
 * seed) from simple, believable rules plus noise, so a network can learn them in seconds.
 */
export interface Sample {
  id: string;
  label: string;
  question: string;
  kind: "category" | "number";
  build: () => DataTable;
}

const round = (v: number, digits = 0) => String(Number(v.toFixed(digits)));

export const samples: Sample[] = [
  {
    id: "exam",
    label: "Exam results",
    question: "Will a student pass, given hours of study and sleep?",
    kind: "category",
    build: () => {
      const rng = createRng(7);
      const rows = Array.from({ length: 160 }, () => {
        const study = rng() * 10;
        const sleep = 4 + rng() * 5;
        const score = 1.1 * study + 1.6 * (sleep - Math.abs(sleep - 7.5) * 1.4) + rng.normal() * 1.6;
        return [round(study, 1), round(sleep, 1), score > 11 ? "pass" : "fail"];
      });
      return {
        columns: [
          { name: "study hours", role: "input" },
          { name: "sleep hours", role: "input" },
          { name: "result", role: "output" },
        ],
        rows,
      };
    },
  },
  {
    id: "fruit",
    label: "Fruit sorter",
    question: "Which fruit is it, from its weight, width and color?",
    kind: "category",
    build: () => {
      const rng = createRng(11);
      const kinds = [
        { name: "apple", weight: 170, width: 7.5, colors: ["red", "green", "yellow"] },
        { name: "orange", weight: 140, width: 7, colors: ["orange"] },
        { name: "banana", weight: 120, width: 3.5, colors: ["yellow", "green"] },
        { name: "lemon", weight: 80, width: 5.5, colors: ["yellow", "green"] },
      ];
      const rows = Array.from({ length: 200 }, (_, i) => {
        const k = kinds[i % kinds.length];
        const color = k.colors[Math.floor(rng() * k.colors.length)];
        return [round(k.weight * (1 + rng.normal() * 0.14)), round(k.width * (1 + rng.normal() * 0.1), 1), color, k.name];
      });
      return {
        columns: [
          { name: "weight (g)", role: "input" },
          { name: "width (cm)", role: "input" },
          { name: "color", role: "input" },
          { name: "fruit", role: "output" },
        ],
        rows,
      };
    },
  },
  {
    id: "houses",
    label: "House prices",
    question: "What is a house worth, from its size, rooms, age and area?",
    kind: "number",
    build: () => {
      const rng = createRng(23);
      const areas = { center: 1.45, suburb: 1, countryside: 0.72 } as const;
      const names = Object.keys(areas) as (keyof typeof areas)[];
      const rows = Array.from({ length: 220 }, () => {
        const area = names[Math.floor(rng() * names.length)];
        const size = 45 + rng() * 160;
        const rooms = Math.max(1, Math.round(size / 32 + rng.normal() * 0.7));
        const age = Math.floor(rng() * 80);
        const price = (size * 2.4 + rooms * 9 + 60) * areas[area] * (1 - age * 0.0035) * (1 + rng.normal() * 0.06);
        return [round(size), String(rooms), String(age), area, round(price)];
      });
      return {
        columns: [
          { name: "size (m²)", role: "input" },
          { name: "rooms", role: "input" },
          { name: "age (years)", role: "input" },
          { name: "area", role: "input" },
          { name: "price (k$)", role: "output" },
        ],
        rows,
      };
    },
  },
];

/** A blank table for people who want to type their own examples. */
export function blankTable(): DataTable {
  return {
    columns: [
      { name: "input 1", role: "input" },
      { name: "input 2", role: "input" },
      { name: "answer", role: "output" },
    ],
    rows: Array.from({ length: 5 }, () => ["", "", ""]),
  };
}
