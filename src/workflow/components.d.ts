/** Built-in components are plain JavaScript, written against the same contract as yours. */
declare module "*.component.js" {
  import type { ComponentModule } from "./sdk";
  const component: ComponentModule;
  export default component;
}
