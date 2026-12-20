/** Generator modules are plain JavaScript so they can be edited live in the app. */
declare module "*.generator.js" {
  export const outputs: string[] | undefined;
  export function generate(options: { random: () => number; count: number; seed?: number }): unknown;
}
