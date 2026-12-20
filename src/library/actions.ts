import type { LucideIcon } from "lucide-react";
import { Registry, type Descriptor } from "../core/registry";
import type { Asset, AssetKind, AssetMeta } from "./types";

/**
 * What a tool can do with an asset. Tools register these; the library shows them as buttons.
 * This is the wiring between tools: a tool never imports another tool, it only offers to use
 * assets of a kind.
 */
export interface AssetAction extends Descriptor {
  icon: LucideIcon;
  kinds: AssetKind[];
  /** Whether this asset fits (checked from metadata, without loading the body). */
  applies?(meta: AssetMeta): boolean;
  run(asset: Asset): void | Promise<void>;
}

export const assetActions = new Registry<AssetAction>("asset action");

export function actionsFor(meta: AssetMeta): AssetAction[] {
  return assetActions.list((a) => a.kinds.includes(meta.kind) && (a.applies?.(meta) ?? true));
}
