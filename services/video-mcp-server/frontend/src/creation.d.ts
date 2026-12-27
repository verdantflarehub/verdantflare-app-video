export function mountCreation(root: HTMLElement, adapters: {
  backToImage(): Promise<unknown>
  call(input: Record<string, unknown>): Promise<unknown>
  preview(id: string, expected?: {artifactId: string; sha256: string}): Promise<{
    source: string; prompt?: string; cover(): Promise<Blob>; media(): Promise<Blob>
    authorize(mime: string): Promise<void>
  }>
  works(): void
  detail(id: string): void
}): {
  start(trigger: HTMLElement, open: () => void): void
  show(): void
  hide(leavingApp?: boolean): void
}
