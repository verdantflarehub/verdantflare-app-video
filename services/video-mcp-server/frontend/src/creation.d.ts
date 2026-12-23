export function mountCreation(root: HTMLElement, adapters: {
  call(input: Record<string, unknown>): Promise<unknown>
  blob(id: string): Promise<Blob>
  preview(id: string): Promise<{prompt?: string; cover(): Promise<Blob>; media(): Promise<Blob>}>
  works(): void
  detail(id: string): void
}): { show(): void; hide(): void }
