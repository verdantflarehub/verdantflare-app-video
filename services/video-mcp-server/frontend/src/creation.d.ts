export function mountCreation(root: HTMLElement, adapters: {
  backToImage(): Promise<unknown>
  call(input: Record<string, unknown>): Promise<unknown>
  blob(id: string): Promise<Blob>
  preview(id: string): Promise<{source: string; prompt?: string; cover(): Promise<Blob>; media(): Promise<Blob>}>
  works(): void
  detail(id: string): void
}): {
  start(trigger: HTMLElement, open: () => void): void
  show(): void
  hide(leavingApp?: boolean): void
}
