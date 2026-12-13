export class ByteBpeTokenizer {
  public readonly bosId = 256;
  public readonly eosId = 257;
  private readonly encoder = new TextEncoder();
  private readonly decoder = new TextDecoder();

  encode(text: string): number[] {
    const bytes = this.encoder.encode(text);
    const ids: number[] = [];
    for (let i = 0; i < bytes.length; i++) {
      ids.push(bytes[i]!);
    }
    return ids;
  }

  decode(tokens: readonly number[]): string {
    const raw: number[] = [];
    for (const tok of tokens) {
      if (tok >= 0 && tok <= 255) {
        raw.push(tok);
      }
    }
    return this.decoder.decode(new Uint8Array(raw));
  }
}
