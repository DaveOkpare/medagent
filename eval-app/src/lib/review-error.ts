/** A failure the API layer reports with a specific HTTP status. */
export class ReviewError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}
