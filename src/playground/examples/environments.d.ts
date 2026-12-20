/** Environment modules are plain JavaScript so they can be edited live in the app. */
declare module "*.environment.js" {
  import type { PlaygroundDefinition, PlaygroundEnvironmentContext, PlaygroundSessionResult } from "../api/types";
  export const playgroundDefinition: PlaygroundDefinition | undefined;
  export function sessionStart(ctx: PlaygroundEnvironmentContext): Promise<void>;
  export function sessionEnd(ctx: PlaygroundEnvironmentContext, result: PlaygroundSessionResult): Promise<void> | void;
}
