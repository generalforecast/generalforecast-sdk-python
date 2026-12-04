// SPDX-FileCopyrightText: General Forecast, Inc.
// SPDX-License-Identifier: MIT

// The General Forecast API client. Dependency-free: `fetch` from Node 20+ or
// the browser, the envelope every route carries, and typed errors.
//
// The hosted plane acts in the organization the API key belongs to: its routes
// name no project (`/v1/predictors/{name}/predict`, the spec's `org.*`
// operations). A `gf serve` answers only the project form of each route
// (`/v1/projects/{project}/...`) and takes the project in every envelope, so a
// client given a `project` sends that form.

import type {
  ApiError,
  Envelope,
  ErrorCode,
  Context,
  ContextList,
  Label,
  Manifest,
  Model,
  ModelList,
  PredictorInfo,
  PredictorInfoList,
  Queries,
  Receipt,
  ResourceKind,
  Result,
  Row,
} from "./types.js";
import { ERROR_CODES, ROUTES, VERSION } from "./types.js";

export * from "./types.js";

export interface Options {
  /** an API key from `gf keys create`; omit for an unauthenticated gf serve */
  apiKey?: string;
  /**
   * the project a `gf serve` scopes its routes to; leave it out for the hosted plane,
   * where the API key names its organization (given there, the client sends each
   * route's deprecated project form)
   */
  project?: string;
  /** `https://app.generalforecast.com` (the default) or a `gf serve` address */
  baseUrl?: string;
  /** replaces the global `fetch`, for tests and custom transports */
  fetch?: typeof fetch;
  /** makes request ids; defaults to a random `r-<32 hex>` */
  requestId?: () => string;
}

/** The ad hoc manifest without its rows: what `predict` adds `queries` and `context` to. */
export type ManifestFragment = Omit<Manifest, "context" | "queries"> & {
  context: Manifest["context"];
  queries: Manifest["queries"];
};

export interface PredictOptions {
  queries: Queries["queries"];
  /** for a live context, the instant to read it as of: RFC 3339 text, epoch seconds or a Date */
  asOf?: string | number | Date;
  /** the hosted environment whose revision scores the queries; `production` if left out */
  env?: string;
}

export interface AppendOptions {
  /** the rows, each with the context's id column, 1 to 100 per call */
  rows: Row[];
  /** names the write, so a retry with the same id applies once */
  writeId: string;
}

export interface LabelOptions {
  target: string;
  /** each row's id and target value, 1 to 100 per call */
  labels: Label[];
  /** names the write, so a retry with the same id applies once */
  writeId: string;
}

/** An API error: the server's `error` object plus the request id from the envelope. */
export class GFError extends Error {
  readonly code: ErrorCode;
  /** the service's finer reason behind `code`, in snake case, such as `authorization_pending` */
  readonly reason: string | undefined;
  readonly param: string | undefined;
  readonly hint: string | undefined;
  readonly limit: number | undefined;
  readonly actual: number | undefined;
  readonly requestId: string | undefined;
  readonly status: number;

  constructor(error: ApiError, status: number, requestId?: string) {
    super(error.message);
    this.name = "GFError";
    this.code = error.code;
    this.reason = error.reason ?? undefined;
    this.param = error.param;
    this.hint = error.hint;
    this.limit = error.limit;
    this.actual = error.actual;
    this.requestId = requestId;
    this.status = status;
  }

  /** The CLI's rendering: `error:` line, then `hint:` and the request id. */
  override toString(): string {
    const lines = [`error: ${this.message}`];
    if (this.hint !== undefined) lines.push(`  hint: ${this.hint}`);
    if (this.requestId !== undefined) lines.push(`  request ${this.requestId}`);
    return lines.join("\n");
  }
}

const DEFAULT_BASE_URL = "https://app.generalforecast.com";

function randomRequestId(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return "r-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function isApiError(value: unknown): value is ApiError {
  if (typeof value !== "object" || value === null) return false;
  const error = value as Record<string, unknown>;
  return (
    typeof error.code === "string" &&
    (ERROR_CODES as readonly string[]).includes(error.code) &&
    typeof error.message === "string"
  );
}

type Reply<T> = Envelope & { result: T };

type Routes = typeof ROUTES;

/** The id of a route the hosted plane answers as `org.<id>`, and a `gf serve` as `<id>`. */
type Twinned = Extract<
  { [K in keyof Routes]: K extends `org.${infer Id}` ? Id : never }[keyof Routes],
  keyof Routes
>;

export class GeneralForecast {
  /** the project a `gf serve` scopes its routes to; undefined for the hosted plane */
  readonly project: string | undefined;
  readonly baseUrl: string;
  private readonly apiKey: string | undefined;
  private readonly fetchImpl: typeof fetch;
  private readonly requestId: () => string;

  readonly predictors: Predictors;
  readonly models: Models;
  readonly contexts: Contexts;

  constructor(options: Options) {
    if (options.project === "") {
      throw new TypeError("project is empty: leave it out for the hosted plane");
    }
    this.project = options.project;
    this.baseUrl = (options.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.apiKey = options.apiKey;
    this.fetchImpl = options.fetch ?? globalThis.fetch;
    this.requestId = options.requestId ?? randomRequestId;
    this.predictors = new Predictors(this);
    this.models = new Models(this);
    this.contexts = new Contexts(this);
  }

  /** Score queries with an ad hoc predictor: a manifest fragment plus `context` and `queries` rows. */
  async predict(manifest: ManifestFragment): Promise<Result> {
    return this.call<Result>(
      this.route("predict"),
      {},
      { kind: "predictor", name: "ad-hoc" },
      manifest,
    );
  }

  /** `GET /readyz`: resolves when every served model is loaded and compiled, else throws GFError(ModelNotReady). */
  async health(): Promise<void> {
    return this.probe(ROUTES.ready.path);
  }

  /** `GET /livez`: resolves while the server answers, whether or not its models are ready yet. */
  async live(): Promise<void> {
    return this.probe(ROUTES.live.path);
  }

  /** A route by its project form's id: that form for a `gf serve`, else its `org.` twin. */
  route(id: Twinned): { method: string; path: string } {
    return this.project === undefined ? ROUTES[`org.${id}`] : ROUTES[id];
  }

  /** A probe outside the envelope: resolves on 200, else throws the error the server sent. */
  private async probe(path: string): Promise<void> {
    const response = await this.fetchImpl(this.baseUrl + path, { method: "GET" });
    if (response.status === 200) return;
    const body: unknown = await response.json().catch(() => undefined);
    const error = (body as { error?: unknown } | undefined)?.error;
    if (isApiError(error)) throw new GFError(error, response.status);
    throw new GFError(
      { code: "Internal", message: `GET ${path} answered ${response.status}` },
      response.status,
    );
  }

  /**
   * Send one enveloped request and unwrap its reply; `query` goes in the URL. The client's
   * `project`, when it has one, fills in a route's `{project}` and goes in the envelope.
   */
  async call<T>(
    route: { method: string; path: string },
    params: Record<string, string>,
    resource: { kind: ResourceKind; name: string },
    payload?: object,
    query?: Record<string, string>,
  ): Promise<T> {
    const requestId = this.requestId();
    const project = this.project;
    const bound: Record<string, string> = project === undefined ? params : { project, ...params };
    const search = query === undefined ? "" : new URLSearchParams(query).toString();
    const path =
      route.path.replace(/\{([a-z_]+)\}/g, (_, key: string) => {
        const value = bound[key];
        if (value === undefined) throw new TypeError(`route needs ${key}`);
        return encodeURIComponent(value);
      }) + (search ? "?" + search : "");
    const headers: Record<string, string> = {
      Accept: "application/json",
      "X-GF-Request-ID": requestId,
    };
    if (project !== undefined) headers["X-GF-Project"] = project;
    if (this.apiKey !== undefined) headers.Authorization = `Bearer ${this.apiKey}`;
    const init: RequestInit = { method: route.method, headers };
    if (route.method !== "GET") {
      headers["Content-Type"] = "application/json";
      // The hosted plane fills in the project an envelope leaves out.
      init.body = JSON.stringify({
        api_version: VERSION,
        ...(project === undefined ? {} : { project }),
        request_id: requestId,
        resource,
        payload: payload ?? {},
      });
    }
    const response = await this.fetchImpl(this.baseUrl + path, init);
    let body: unknown;
    try {
      body = await response.json();
    } catch {
      throw new GFError(
        { code: "Internal", message: `${route.method} ${path} answered ${response.status} without JSON` },
        response.status,
        requestId,
      );
    }
    const envelope = body as Partial<Envelope & { result?: T; error?: unknown }>;
    if (isApiError(envelope.error)) {
      throw new GFError(envelope.error, response.status, envelope.request_id ?? requestId);
    }
    if (
      response.status !== 200 ||
      envelope.api_version !== VERSION ||
      (project !== undefined && envelope.project !== project) ||
      envelope.request_id !== requestId ||
      envelope.resource?.kind !== resource.kind ||
      envelope.resource?.name !== resource.name ||
      envelope.result === undefined
    ) {
      throw new GFError(
        { code: "Internal", message: `${route.method} ${path} answered with a reply that does not match the request` },
        response.status,
        requestId,
      );
    }
    return envelope.result;
  }
}

export class Predictors {
  constructor(private readonly client: GeneralForecast) {}

  /** Score queries with a predictor; its revision supplies the model, target and context. */
  async predict(name: string, options: PredictOptions): Promise<Result> {
    const payload: Queries = { queries: options.queries };
    if (options.asOf !== undefined) {
      payload.as_of = options.asOf instanceof Date ? options.asOf.toISOString() : options.asOf;
    }
    return this.client.call<Result>(
      this.client.route("predictors.predict"),
      { name },
      { kind: "predictor", name },
      payload,
      options.env === undefined ? undefined : { env: options.env },
    );
  }

  async list(): Promise<PredictorInfo[]> {
    const result = await this.client.call<PredictorInfoList>(
      this.client.route("predictors.list"),
      {},
      { kind: "predictor", name: "predictors" },
    );
    return result.predictors;
  }

  async get(name: string): Promise<PredictorInfo> {
    return this.client.call<PredictorInfo>(
      this.client.route("predictors.get"),
      { name },
      { kind: "predictor", name },
    );
  }
}

export class Models {
  constructor(private readonly client: GeneralForecast) {}

  async list(): Promise<Model[]> {
    const result = await this.client.call<ModelList>(
      this.client.route("models.list"),
      {},
      { kind: "model", name: "models" },
    );
    return result.models;
  }

  /** One model by its short name, such as `tabicl-v2`, or its name, such as `tabicl-v2-classifier`. */
  async get(name: string): Promise<Model> {
    return this.client.call<Model>(
      this.client.route("models.get"),
      { model: name },
      { kind: "model", name },
    );
  }
}

/** Hosted contexts: the data a model learns from; a live one's rows are appended and labeled as they arrive. */
export class Contexts {
  constructor(private readonly client: GeneralForecast) {}

  async list(): Promise<Context[]> {
    const result = await this.client.call<ContextList>(
      this.client.route("contexts.list"),
      {},
      { kind: "context", name: "contexts" },
    );
    return result.contexts;
  }

  async get(name: string): Promise<Context> {
    return this.client.call<Context>(
      this.client.route("contexts.get"),
      { name },
      { kind: "context", name },
    );
  }

  /** Append rows; the receipt is durable acceptance, not yet serving visibility. */
  async append(name: string, options: AppendOptions): Promise<Receipt> {
    return this.client.call<Receipt>(
      this.client.route("contexts.append"),
      { name },
      { kind: "context", name },
      { write_id: options.writeId, rows: options.rows },
    );
  }

  /** Attach one target's values to rows already in the context. */
  async label(name: string, options: LabelOptions): Promise<Receipt> {
    return this.client.call<Receipt>(
      this.client.route("contexts.label"),
      { name },
      { kind: "context", name },
      { write_id: options.writeId, target: options.target, labels: options.labels },
    );
  }
}
